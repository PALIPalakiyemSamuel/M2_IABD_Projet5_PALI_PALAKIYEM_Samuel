import cv2
import numpy as np
import matplotlib.pyplot as plt

path = "datasets/BCCD_Dataset-master/BCCD/JPEGImages/BloodImage_00000.jpg"
bgr = cv2.imread(path, cv2.IMREAD_COLOR)
gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

# 1) Flat-field
fond = cv2.GaussianBlur(gray, (0, 0), sigmaX=50)
flat = cv2.divide(gray, fond, scale=float(np.mean(fond)))

# 2) CLAHE
clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
l_clahe = clahe.apply(flat)

# 3) Médian
denoised = cv2.medianBlur(l_clahe, 5)

# 4) Morphologie
k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
opened = cv2.morphologyEx(denoised, cv2.MORPH_OPEN, k)
closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, k)

# Planche de controle
fig, ax = plt.subplots(2, 3, figsize=(18, 12))
ax[0,0].imshow(gray, cmap="gray");     ax[0,0].set_title("Original gris")
ax[0,1].imshow(fond, cmap="gray");     ax[0,1].set_title("Fond estime (sigma=50)")
ax[0,2].imshow(flat, cmap="gray");     ax[0,2].set_title("Flat-field")
ax[1,0].imshow(l_clahe, cmap="gray"); ax[1,0].set_title("CLAHE")
ax[1,1].imshow(denoised, cmap="gray"); ax[1,1].set_title("Median (5)")
ax[1,2].imshow(closed, cmap="gray");   ax[1,2].set_title("Morph (open+close)")
for a in ax.flat: a.axis("off")
plt.tight_layout()
plt.savefig("outputs/M2_flatfield_clahe.png", dpi=120)
print("Sauvegarde: outputs/M2_flatfield_clahe.png")


sombre = (gray * 0.6).astype(np.uint8)
fond_s = cv2.GaussianBlur(sombre, (0,0), sigmaX=50)
flat_s = cv2.divide(sombre, fond_s, scale=float(np.mean(fond_s)))
cv2.imwrite("outputs/M2_flat_sombre.png", flat_s)