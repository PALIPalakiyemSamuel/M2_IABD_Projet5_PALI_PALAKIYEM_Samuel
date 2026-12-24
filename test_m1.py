import cv2
import numpy as np
import matplotlib.pyplot as plt

# 1) Charger UNE image BCCD (3 canaux, pas de canal alpha)
path = "datasets/BCCD_Dataset-master/BCCD/JPEGImages/BloodImage_00000.jpg"
bgr = cv2.imread(path, cv2.IMREAD_COLOR)
print("shape:", bgr.shape, "dtype:", bgr.dtype)

# 2) Les 3 espaces colorimetriques
gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
hsv  = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
lab  = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
L, a, b = cv2.split(lab)
print("L:", L.shape, "a:", a.shape, "b:", b.shape)
print("a min/max:", a.min(), a.max(), " b min/max:", b.min(), b.max())

# 3) Planche de controle : original + canaux a* et b*
rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
fig, ax = plt.subplots(1, 3, figsize=(15, 5))
ax[0].imshow(rgb);          ax[0].set_title("Original (RGB)")
ax[1].imshow(a, cmap="gray", vmin=0, vmax=255); ax[1].set_title("Canal a*")
ax[2].imshow(b, cmap="gray", vmin=0, vmax=255); ax[2].set_title("Canal b*")
for x in ax: x.axis("off")
plt.tight_layout()
plt.savefig("outputs/M1_lab_channels.png", dpi=120)
print("Sauvegarde: outputs/M1_lab_channels.png")

# Echantillons : change les coordonnees (x, y) en regardant l'image
# (x = colonne, y = ligne). Astuce : clique dans l'image affichee par matplotlib
# pour lire (x, y) dans le coin en bas a droite.
pts = {
    "fond":    (30, 30),
    "noyau":   (410, 260),   # centre d'un globule blanc (a ajuster)
    "cyto":    (450, 300),   # cytoplasme autour du noyau
    "globule_rouge": (200, 200),
}
for nom, (x, y) in pts.items():
    print(f"{nom:14s} BGR={bgr[y, x]}  Lab={lab[y, x]}  HSV={hsv[y, x]}")

# Bornes (L, a, b) a AJUSTER avec tes mesures de l'etape 2
# Exemple : noyau = violet/bleu fonce -> L bas-moyen, a bas, b bas
lower = (0, 139, 80)
upper = (165, 165, 118)
mask_nuclei = cv2.inRange(lab, lower, upper)   # 255 = pixel retenu

# Histogramme 2D des couples (a*, b*), seulement sur les pixels du masque
hist2d = cv2.calcHist([lab], [1, 2], mask_nuclei, [64, 64], [0, 256, 0, 256])
cv2.normalize(hist2d, hist2d, 0, 1, cv2.NORM_MINMAX)
print("hist2d:", hist2d.shape, "somme:", float(hist2d.sum()))

fig, ax = plt.subplots(1, 4, figsize=(20, 5))
ax[0].imshow(rgb);                           ax[0].set_title("Original")
ax[1].imshow(a, cmap="gray", vmin=0, vmax=255); ax[1].set_title("a*")
ax[2].imshow(b, cmap="gray", vmin=0, vmax=255); ax[2].set_title("b*")
ax[3].imshow(mask_nuclei, cmap="gray");      ax[3].set_title("Masque noyaux")
for x in ax: x.axis("off")
plt.tight_layout()
plt.savefig("outputs/M1_lab_mask.png", dpi=120)

sombre = (bgr * 0.6).astype(np.uint8)     # image sombre (robustesse)
lab_s = cv2.cvtColor(sombre, cv2.COLOR_BGR2LAB)
mask_s = cv2.inRange(lab_s, lower, upper)
cv2.imwrite("outputs/M1_mask_sombre.png", mask_s)