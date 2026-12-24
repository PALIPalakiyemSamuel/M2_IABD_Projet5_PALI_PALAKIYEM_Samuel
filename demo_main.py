"""demo_main.py - Phase 4 : demonstration complete du pipeline M1->M6.

Charge le modele SVM entraine (svm_m5.joblib), lance le pipeline complet
sur une image BCCD, affiche les resultats M1->M6 et les classes predites
pour chaque cellule detectee.
"""

import os
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import matplotlib.pyplot as plt
import joblib

from pipeline_m1_to_m6 import MasterVisionPipelineM1toM6

OUT = "outputs"
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------- helpers
def parse_crops(img_path, xml_path):
    bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
    tree = ET.parse(xml_path)
    crops = []
    for obj in tree.getroot().findall("object"):
        name = obj.find("name").text
        bb = obj.find("bndbox")
        x1 = int(bb.find("xmin").text); y1 = int(bb.find("ymin").text)
        x2 = int(bb.find("xmax").text); y2 = int(bb.find("ymax").text)
        crop = bgr[y1:y2, x1:x2]
        if crop.size == 0:
            continue
        crop = cv2.resize(crop, (64, 64))
        crops.append((name, crop, (x1, y1, x2, y2)))
    return bgr, crops


# ---------------------------------------------------------------- main
img_path = "datasets/BCCD_Dataset-master/BCCD/JPEGImages/BloodImage_00000.jpg"
xml_path = "datasets/BCCD_Dataset-master/BCCD/Annotations/BloodImage_00000.xml"
frame, crops = parse_crops(img_path, xml_path)

# load model
model = joblib.load(os.path.join(OUT, "svm_m5.joblib"))
print("modele charge:", os.path.join(OUT, "svm_m5.joblib"))

# run pipeline M1->M4 on the image
pipe = MasterVisionPipelineM1toM6()
m1 = pipe.step_m1_color_and_histograms(frame)
m2 = pipe.step_m2_preprocessing_and_morphology(m1)
m3 = pipe.step_m3_shape_detection_and_descriptors(m2)
m4 = pipe.step_m4_segmentation_and_clustering(m2, frame)

# M5 : features + prediction
crop_imgs = [c[1] for c in crops]
m5 = pipe.step_m5_classification_features(crop_imgs)
preds = model.predict(m5["features"])

print("\n=== Resultats pipeline ===")
print("M1 masque noyau (px):", int((m1["mask_nuclei"] > 0).sum()))
print("M2 enhanced min/max:", int(m2["enhanced_gray"].min()), int(m2["enhanced_gray"].max()))
print("M3 contours:", len(m3["contours"]), "| cercles:",
      0 if m3["circles"] is None else len(m3["circles"][0]))
print("M4 IoU:", m4["iou"], "| cellules watershed:",
      len(np.unique(m4["markers"])) - 2)

print("\n=== Predictions M5 ===")
for (true_name, crop, box), pred in zip(crops, preds):
    print(f"  vrai={true_name:10s} -> predit={pred}")

# M6 : motion on HeLa
prev = cv2.imread("datasets/DIC-C2DH-HeLa/01/t005.tif", cv2.IMREAD_GRAYSCALE)
curr = cv2.imread("datasets/DIC-C2DH-HeLa/01/t006.tif", cv2.IMREAD_GRAYSCALE)
m6 = pipe.step_m6_motion_and_speed(prev, curr)
print("\n=== M6 ===")
print("points suivis:", len(m6["tracks"][0]))
print("deplacement moyen (px):", round(m6["mean_px"], 2))
print("vitesse (um/h):", round(m6["speed_umh"], 2))

# ---------------------------------------------------------------- figure
fig, axes = plt.subplots(2, 3, figsize=(18, 12))
axes[0, 0].imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
axes[0, 0].set_title("Original + predictions")
# draw boxes + predicted labels
vis = frame.copy()
for (true_name, crop, (x1, y1, x2, y2)), pred in zip(crops, preds):
    cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(vis, str(pred), (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (0, 255, 0), 1)
axes[0, 0].imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))

axes[0, 1].imshow(m1["mask_nuclei"], cmap="gray")
axes[0, 1].set_title("M1 masque noyaux")

axes[0, 2].imshow(m2["enhanced_gray"], cmap="gray")
axes[0, 2].set_title("M2 enhanced")

# M3 contours
m3vis = frame.copy()
for c in m3["contours"]:
    cv2.drawContours(m3vis, [c], -1, (0, 255, 0), 1)
axes[1, 0].imshow(cv2.cvtColor(m3vis, cv2.COLOR_BGR2RGB))
axes[1, 0].set_title("M3 contours")

axes[1, 1].imshow(m4["markers"], cmap="tab20")
axes[1, 1].set_title("M4 watershed")

# M6 flow (dense)
flow = m6["flow"]
mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
hsv = np.zeros((prev.shape[0], prev.shape[1], 3), dtype=np.uint8)
hsv[..., 0] = ang * 180 / np.pi / 2
hsv[..., 1] = 255
hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)
axes[1, 2].imshow(cv2.cvtColor(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR),
                               cv2.COLOR_BGR2RGB))
axes[1, 2].set_title("M6 Farneback")

for ax in axes.flat:
    ax.axis("off")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "demo_main.png"), dpi=120)
plt.close()
print("\ndemo sauvegardee:", os.path.join(OUT, "demo_main.png"))
