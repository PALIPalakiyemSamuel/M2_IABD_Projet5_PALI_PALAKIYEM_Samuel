import cv2
import numpy as np
import matplotlib.pyplot as plt
import os, glob

# --- Part A : BCCD image (watershed + kmeans) ---
path = "datasets/BCCD_Dataset-master/BCCD/JPEGImages/BloodImage_00000.jpg"
bgr = cv2.imread(path, cv2.IMREAD_COLOR)
gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

# M2 again
fond = cv2.GaussianBlur(gray, (0, 0), sigmaX=50)
flat = cv2.divide(gray, fond, scale=float(np.mean(fond)))
clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
enh = clahe.apply(flat)
den = cv2.medianBlur(enh, 5)
k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
morph = cv2.morphologyEx(cv2.morphologyEx(den, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)

# 1) Otsu
_, thr = cv2.threshold(enh, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

# 2) Distance transform
dist = cv2.distanceTransform(thr, cv2.DIST_L2, 5)
sure_fg = (dist > 0.5 * dist.max()).astype(np.uint8) * 255

# 3) Watershed
sure_bg = cv2.dilate(thr, k, iterations=3)
unknown = cv2.subtract(sure_bg, sure_fg)
n, markers = cv2.connectedComponents(sure_fg)
markers = markers + 1
markers[unknown == 255] = 0
markers = cv2.watershed(bgr, markers.astype(np.int32))
ws_vis = bgr.copy()
ws_vis[markers == -1] = [0, 0, 255]   # red boundaries
n_cells = len(np.unique(markers)) - 2
print("cellules separees (watershed) :", n_cells)

# 4) k-means K=3 on color
Z = bgr.reshape(-1, 3).astype(np.float32)
crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
_, labels, centers = cv2.kmeans(Z, 3, None, crit, 10, cv2.KMEANS_RANDOM_CENTERS)
km = labels.reshape(bgr.shape[:2]).astype(np.uint8)
print("centres k-means :", centers.flatten().tolist())

# Planche A
fig, ax = plt.subplots(2, 3, figsize=(18, 12))
ax[0,0].imshow(enh, cmap="gray");        ax[0,0].set_title("Enhanced")
ax[0,1].imshow(thr, cmap="gray");        ax[0,1].set_title("Otsu")
ax[0,2].imshow(dist, cmap="jet");        ax[0,2].set_title("Distance transform")
ax[1,0].imshow(sure_fg, cmap="gray");    ax[1,0].set_title("Sure foreground")
ax[1,1].imshow(cv2.cvtColor(ws_vis, cv2.COLOR_BGR2RGB)); ax[1,1].set_title("Watershed")
ax[1,2].imshow(km, cmap="tab10");        ax[1,2].set_title("k-means K=3")
for a in ax.flat: a.axis("off")
plt.tight_layout()
plt.savefig("outputs/M4_watershed_kmeans.png", dpi=120)

# --- Part B : IoU on one BBBC038 image ---
folders = sorted(os.listdir("datasets/stage1_train"))
f = folders[0]
img_path = glob.glob(f"datasets/stage1_train/{f}/images/*.png")[0]
mask_paths = glob.glob(f"datasets/stage1_train/{f}/masks/*.png")
img = cv2.imread(img_path, cv2.IMREAD_COLOR)
gt = np.zeros(img.shape[:2], dtype=np.uint8)
for mp in mask_paths:
    m = cv2.imread(mp, cv2.IMREAD_GRAYSCALE)
    gt = cv2.bitwise_or(gt, (m > 0).astype(np.uint8) * 255)

# simple segmentation: gray + Otsu
g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
_, seg = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

def iou(a, b):
    inter = np.logical_and(a > 0, b > 0).sum()
    union = np.logical_or(a > 0, b > 0).sum()
    return inter / union if union else 0.0

print("IoU (Otsu vs GT) :", round(iou(seg, gt), 3))

# save comparison
comp = np.hstack([img, cv2.cvtColor(seg, cv2.COLOR_GRAY2BGR), cv2.cvtColor(gt, cv2.COLOR_GRAY2BGR)])
cv2.imwrite("outputs/M4_bbbc038_iou.png", comp)
print("Sauvegarde: outputs/M4_watershed_kmeans.png, M4_bbbc038_iou.png")