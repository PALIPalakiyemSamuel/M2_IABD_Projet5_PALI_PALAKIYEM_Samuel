"""train_eval_m5.py - Phase 4 : entrainement et evaluation M5.

Charge les crops BCCD (WBC / RBC / Platelets), extrait le vecteur hybride
(HOG manuel + histogrammes HSV/Lab + forme), entraine un SVM RBF avec
GridSearchCV + StratifiedKFold, et sauvegarde :
  - outputs/confusion_matrix_m5.png
  - outputs/classification_report_m5.json
  - outputs/svm_m5.joblib
  - outputs/M5_exemples_crops.png
"""

import os
import glob
import json
import random
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import matplotlib.pyplot as plt
import joblib

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC, LinearSVC
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.metrics import confusion_matrix, classification_report

random.seed(42)
np.random.seed(42)

OUT = "outputs"
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------- HOG manuel
def hog_features(gray):
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=1)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=1)
    mag = np.sqrt(gx ** 2 + gy ** 2)
    ang = np.arctan2(gy, gx) * 180.0 / np.pi
    ang[ang < 0] += 180.0
    ncells, cell_size, nbins = 8, 8, 9
    bin_width = 180.0 / nbins
    cells = np.zeros((ncells, ncells, nbins), dtype=np.float32)
    for cy in range(ncells):
        for cx in range(ncells):
            for y in range(cell_size):
                for x in range(cell_size):
                    m = mag[cy * cell_size + y, cx * cell_size + x]
                    a_ = ang[cy * cell_size + y, cx * cell_size + x]
                    b0 = int(a_ // bin_width) % nbins
                    b1 = (b0 + 1) % nbins
                    frac = a_ / bin_width - b0
                    cells[cy, cx, b0] += m * (1 - frac)
                    cells[cy, cx, b1] += m * frac
    feat = []
    for by in range(ncells - 1):
        for bx in range(ncells - 1):
            block = cells[by:by + 2, bx:bx + 2, :].ravel()
            nrm = np.linalg.norm(block) + 1e-6
            block = block / nrm
            block = np.clip(block, 0, 0.2)
            nrm2 = np.linalg.norm(block) + 1e-6
            block = block / nrm2
            feat.append(block)
    return np.concatenate(feat).astype(np.float32)


def features_leucocyte(patch_bgr):
    h = hog_features(cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2GRAY))
    hsv = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2LAB)
    hsv_hist = cv2.calcHist([hsv], [0, 1], None, [16, 16],
                            [0, 180, 0, 256]).flatten()
    lab_hist = cv2.calcHist([lab], [1, 2], None, [16, 16],
                            [0, 256, 0, 256]).flatten()
    gray = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2GRAY)
    _, m = cv2.threshold(gray, 0, 255,
                         cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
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


# ---------------------------------------------------------------- chargement
def parse_image(img_path, xml_path):
    bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
    if bgr is None:
        return []
    tree = ET.parse(xml_path)
    out = []
    for obj in tree.getroot().findall("object"):
        name = obj.find("name").text
        bb = obj.find("bndbox")
        x1 = int(bb.find("xmin").text); y1 = int(bb.find("ymin").text)
        x2 = int(bb.find("xmax").text); y2 = int(bb.find("ymax").text)
        crop = bgr[y1:y2, x1:x2]
        if crop.size == 0:
            continue
        crop = cv2.resize(crop, (64, 64))
        out.append((name, crop))
    return out


# Collect crops, balance RBC down to ~400, split by image id
all_crops = []   # (img_id, class, crop)
rbc_budget = 400
rbc_count = 0
examples = {cls: [] for cls in ('WBC', 'RBC', 'Platelets')}
for xml_path in sorted(glob.glob("datasets/BCCD_Dataset-master/BCCD/Annotations/*.xml")):
    img_id = os.path.basename(xml_path).replace(".xml", "")
    img_path = "datasets/BCCD_Dataset-master/BCCD/JPEGImages/" + img_id + ".jpg"
    for name, crop in parse_image(img_path, xml_path):
        if name == "RBC":
            if rbc_count >= rbc_budget:
                continue
            rbc_count += 1
        all_crops.append((img_id, name, crop))
        if len(examples.get(name, [])) < 4:
            examples.setdefault(name, []).append(crop.copy())

print("total crops:", len(all_crops))
from collections import Counter
print(Counter(c[1] for c in all_crops))

# split image ids 80/20
img_ids = sorted(set(c[0] for c in all_crops))
train_ids, test_ids = train_test_split(img_ids, test_size=0.2, random_state=42)
train_set, test_set = set(train_ids), set(test_ids)

X_train, y_train = [], []
X_test, y_test = [], []
for img_id, name, crop in all_crops:
    feat = features_leucocyte(crop)
    if img_id in train_set:
        X_train.append(feat); y_train.append(name)
    else:
        X_test.append(feat); y_test.append(name)

X_train = np.array(X_train); y_train = np.array(y_train)
X_test = np.array(X_test);   y_test = np.array(y_test)
class_names = sorted(set(y_train) | set(y_test))
print("train:", X_train.shape, "test:", X_test.shape)
print("classes:", class_names)

# ---------------------------------------------------------------- GridSearch
pipe = make_pipeline(StandardScaler(),
                     SVC(kernel="rbf", class_weight="balanced"))
grid = GridSearchCV(
    pipe,
    param_grid={"svc__C": [0.1, 1, 10, 100],
                "svc__gamma": ["scale", 0.01, 0.001]},
    cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
    scoring="f1_macro", n_jobs=-1, refit=True)
grid.fit(X_train, y_train)
print("best params:", grid.best_params_)
print("best cv f1_macro:", round(grid.best_score_, 4))

best = grid.best_estimator_
pred = best.predict(X_test)

# LinearSVC comparison
lin = make_pipeline(StandardScaler(),
                    LinearSVC(class_weight="balanced", max_iter=5000, random_state=42))
lin.fit(X_train, y_train)
lin_pred = lin.predict(X_test)
from sklearn.metrics import f1_score
print("LinearSVC test f1_macro:", round(f1_score(y_test, lin_pred, average="macro"), 4))
print("RBF test f1_macro:", round(f1_score(y_test, pred, average="macro"), 4))

# ---------------------------------------------------------------- metrics
cm = confusion_matrix(y_test, pred, labels=class_names)
report = classification_report(y_test, pred, target_names=class_names,
                               digits=3, output_dict=True)
print(classification_report(y_test, pred, target_names=class_names, digits=3))

# save confusion matrix image
fig, ax = plt.subplots(figsize=(6, 5))
im = ax.imshow(cm, cmap="Blues")
ax.set_xticks(range(len(class_names))); ax.set_xticklabels(class_names, rotation=45)
ax.set_yticks(range(len(class_names))); ax.set_yticklabels(class_names)
for i in range(len(class_names)):
    for j in range(len(class_names)):
        ax.text(j, i, cm[i, j], ha="center", va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black")
ax.set_xlabel("Predit"); ax.set_ylabel("Vrai")
ax.set_title("Matrice de confusion M5")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "confusion_matrix_m5.png"), dpi=120)
plt.close()

with open(os.path.join(OUT, "classification_report_m5.json"), "w") as f:
    json.dump({"classes": class_names,
               "confusion_matrix": cm.tolist(),
               "report": report,
               "best_params": grid.best_params_,
               "best_cv_f1_macro": float(grid.best_score_)}, f, indent=2)

joblib.dump(best, os.path.join(OUT, "svm_m5.joblib"))
print("modele sauvegarde:", os.path.join(OUT, "svm_m5.joblib"))

# ---------------------------------------------------------------- exemples crops
fig, axes = plt.subplots(len(class_names), 4, figsize=(8, 2 * len(class_names)))
for ci, cls in enumerate(class_names):
    for k in range(4):
        ax = axes[ci, k] if len(class_names) > 1 else axes[k]
        if k < len(examples.get(cls, [])):
            ax.imshow(cv2.cvtColor(examples[cls][k], cv2.COLOR_BGR2RGB))
        ax.axis("off")
    axes[ci, 0].set_ylabel(cls, rotation=0, labelpad=40, va="center")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "M5_exemples_crops.png"), dpi=120)
plt.close()
print("termine.")
