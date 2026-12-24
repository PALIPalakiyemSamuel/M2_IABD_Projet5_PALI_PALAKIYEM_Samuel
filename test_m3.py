import cv2
import numpy as np
import matplotlib.pyplot as plt

path = "datasets/BCCD_Dataset-master/BCCD/JPEGImages/BloodImage_00000.jpg"
bgr = cv2.imread(path, cv2.IMREAD_COLOR)
gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

# Reprise M2 (flat-field + CLAHE + median + morpho)
fond = cv2.GaussianBlur(gray, (0, 0), sigmaX=50)
flat = cv2.divide(gray, fond, scale=float(np.mean(fond)))
clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
enh = clahe.apply(flat)
den = cv2.medianBlur(enh, 5)
k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
morph = cv2.morphologyEx(cv2.morphologyEx(den, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)

# 1) HoughCircles : detection des globules rouges
circles = cv2.HoughCircles(enh, cv2.HOUGH_GRADIENT, dp=1.2, minDist=20,
                           param1=50, param2=30, minRadius=15, maxRadius=35)
print("cercles detectes :", 0 if circles is None else len(circles[0]))

# 2) Contours sur le masque Otsu
_, thr = cv2.threshold(morph, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
cnts, _ = cv2.findContours(thr, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
print("contours trouves :", len(cnts))

# 3) Circularite + moments Hu pour chaque contour
rows = []
for c in cnts:
    area = cv2.contourArea(c)
    peri = cv2.arcLength(c, True)
    if peri == 0 or area < 50:
        continue
    circ = 4 * np.pi * area / (peri * peri)
    M = cv2.moments(c)
    hu = cv2.HuMoments(M).flatten()
    rows.append((area, peri, circ, hu))

# Tri par aire decroissante, affiche les 8 plus gros
rows.sort(key=lambda r: r[0], reverse=True)
print(f"{'aire':>7} {'peri':>7} {'circularite':>12}")
for area, peri, circ, hu in rows[:8]:
    print(f"{area:7.0f} {peri:7.1f} {circ:12.3f}")

# 4) Dessin : contours + cercles Hough
out = bgr.copy()
for c in cnts:
    cv2.drawContours(out, [c], -1, (0, 255, 0), 1)
if circles is not None:
    for (x, y, r) in circles[0]:
        cv2.circle(out, (int(x), int(y)), int(r), (0, 0, 255), 2)
cv2.imwrite("outputs/M3_contours_circles.png", out)

# Planche
fig, ax = plt.subplots(1, 3, figsize=(18, 6))
ax[0].imshow(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)); ax[0].set_title("Original")
ax[1].imshow(thr, cmap="gray"); ax[1].set_title("Seuil Otsu (contours)")
ax[2].imshow(cv2.cvtColor(out, cv2.COLOR_BGR2RGB)); ax[2].set_title("Contours (vert) + Hough (rouge)")
for a in ax: a.axis("off")
plt.tight_layout()
plt.savefig("outputs/M3_planche.png", dpi=120)
print("Sauvegarde: outputs/M3_contours_circles.png, M3_planche.png")