import cv2
import numpy as np
import xml.etree.ElementTree as ET
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline

# --- 1) Parser une image BCCD + ses boites ---
def parse_bccd(img_path, xml_path):
    bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
    tree = ET.parse(xml_path)
    crops = []
    for obj in tree.getroot().findall("object"):
        name = obj.find("name").text
        bb = obj.find("bndbox")
        x1, y1 = int(bb.find("xmin").text), int(bb.find("ymin").text)
        x2, y2 = int(bb.find("xmax").text), int(bb.find("ymax").text)
        crop = bgr[y1:y2, x1:x2]
        if crop.size == 0:
            continue
        crop = cv2.resize(crop, (64, 64))
        crops.append((name, crop))
    return crops

img_path = "datasets/BCCD_Dataset-master/BCCD/JPEGImages/BloodImage_00000.jpg"
xml_path = "datasets/BCCD_Dataset-master/BCCD/Annotations/BloodImage_00000.xml"
crops = parse_bccd(img_path, xml_path)
print("crops extraits :", [(n, c.shape) for n, c in crops])

def hog_features(gray):
    # HOG manuel (cv2.HOGDescriptor indisponible dans ce build)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=1)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=1)
    mag = np.sqrt(gx**2 + gy**2)
    ang = np.arctan2(gy, gx) * 180.0 / np.pi
    ang[ang < 0] += 180.0
    ncells, cell_size, nbins = 8, 8, 9
    bin_width = 180.0 / nbins
    cells = np.zeros((ncells, ncells, nbins), dtype=np.float32)
    for cy in range(ncells):
        for cx in range(ncells):
            for y in range(cell_size):
                for x in range(cell_size):
                    m = mag[cy*cell_size+y, cx*cell_size+x]
                    a = ang[cy*cell_size+y, cx*cell_size+x]
                    b0 = int(a // bin_width) % nbins
                    b1 = (b0 + 1) % nbins
                    frac = a / bin_width - b0
                    cells[cy, cx, b0] += m * (1 - frac)
                    cells[cy, cx, b1] += m * frac
    feat = []
    for by in range(ncells-1):
        for bx in range(ncells-1):
            block = cells[by:by+2, bx:bx+2, :].ravel()
            n = np.linalg.norm(block) + 1e-6
            block = block / n
            block = np.clip(block, 0, 0.2)
            n2 = np.linalg.norm(block) + 1e-6
            block = block / n2
            feat.append(block)
    return np.concatenate(feat).astype(np.float32)

# --- 2) Vecteur de caracteristiques hybride ---
def features_leucocyte(patch_bgr):
    # (1) HOG (manuel, 1764 dims)
    gray_hog = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2GRAY)
    h = hog_features(gray_hog)

    # (2) Couleur : histogrammes HSV et Lab
    hsv = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2LAB)
    hsv_hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256]).flatten()
    lab_hist = cv2.calcHist([lab], [1, 2], None, [16, 16], [0, 256, 0, 256]).flatten()

    # (3) Forme : sur masque Otsu du gris
    gray = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2GRAY)
    _, m = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        circ, sol = 0.0, 0.0
        hu = np.zeros(7)
    else:
        c = max(cnts, key=cv2.contourArea)
        area = cv2.contourArea(c)
        perim = cv2.arcLength(c, True)
        circ = 4 * np.pi * area / (perim ** 2 + 1e-6)
        sol = area / (cv2.contourArea(cv2.convexHull(c)) + 1e-6)
        hu = cv2.HuMoments(cv2.moments(c)).flatten()
        hu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-30)

    f = np.concatenate([h,
                        hsv_hist / (hsv_hist.sum() + 1e-6),
                        lab_hist / (lab_hist.sum() + 1e-6),
                        [circ, sol], hu])
    return f.astype(np.float32)

# Test sur le premier crop
name, crop = crops[0]
f = features_leucocyte(crop)
print("classe:", name, "| dimension vecteur:", f.shape[0])
print("HOG dim=1764, HSV=256, Lab=256, forme=2, Hu=7 -> total", 1764+256+256+2+7)

# --- 3) Mini SVM sur les crops d'UNE image (demo, pas une vraie eval) ---
X = np.array([features_leucocyte(c) for _, c in crops])
y = np.array([n for n, _ in crops])
print("classes:", np.unique(y), "| nb samples:", len(y))

# Avec 1 seule image il n'y a pas assez de donnees pour une vraie eval.
# On montre juste que le pipeline tourne.
pipe = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=10, gamma="scale",
                                           class_weight="balanced"))
# Entrainement sur tout (demo uniquement)
pipe.fit(X, y)
print("score train (demo) :", round(pipe.score(X, y), 3))

# Planche des crops
fig, ax = plt.subplots(1, len(crops), figsize=(3*len(crops), 3))
if len(crops) == 1:
    ax = [ax]
for i, (n, c) in enumerate(crops):
    ax[i].imshow(cv2.cvtColor(c, cv2.COLOR_BGR2RGB))
    ax[i].set_title(n)
    ax[i].axis("off")
plt.tight_layout()
plt.savefig("outputs/M5_crops_features.png", dpi=120)
print("Sauvegarde: outputs/M5_crops_features.png")