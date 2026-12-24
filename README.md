# M2 IABD - Projet 5 : Imagerie biomédicale (vision par ordinateur)

Auteur : PALI PALAKIYEM Samuel
Cours : M2 IABD - Computer Vision (CCOpenCV 2026-2027)

## Objectif

Pipeline de vision par ordinateur pour l'imagerie biomédicale, validé sur
trois datasets officiels : BCCD, BBBC038 (stage1_train) et Cell Tracking
Challenge (DIC-C2DH-HeLa). Modules M1 à M6 + classification M5 + mouvement M6.

## Structure

```
M2_IABD_Projet5_PALI_PALAKIYEM_Samuel/
├── audit_dataset.py          # Phase 2 : audit SHA-256 + stats
├── pipeline_m1_to_m6.py      # Phase 4 : pipeline complet M1->M6
├── train_eval_m5.py          # Phase 4 : entrainement/evaluation M5
├── demo_main.py              # Phase 4 : demonstration complete
├── test_m1.py ... test_m6.py # scripts de test par module
├── check_datasets.py         # verification des datasets
├── requirements.txt
├── datasets/                 # BCCD, stage1_train, DIC-C2DH-HeLa
└── outputs/                  # figures, rapports, modele
```

## Installation

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Dependances principales : opencv-python, numpy, scikit-learn, matplotlib, joblib.

## Execution

```powershell
# Audit des datasets
python audit_dataset.py

# Modules (tests unitaires)
python test_m1.py
python test_m2.py
python test_m3.py
python test_m4.py
python test_m5.py
python test_m6.py

# Phase 4
python train_eval_m5.py
python demo_main.py
python pipeline_m1_to_m6.py
```

## Datasets

- BCCD : 364 images 640x480, annotations XML (WBC, RBC, Platelets).
- BBBC038 : 670 images 256x256 RGBA + masques par cellule.
- DIC-C2DH-HeLa : 84 frames 512x512 tif (sequence temporelle).

## Sorties principales (outputs/)

- M1_lab_channels.png, M1_lab_mask.png, M1_mask_sombre.png
- M2_flatfield_clahe.png
- M3_contours_circles.png, M3_planche.png
- M4_watershed_kmeans.png, M4_bbbc038_iou.png
- M5_crops_features.png, confusion_matrix_m5.png, classification_report_m5.json, svm_m5.joblib
- M6_optical_flow.png
- demo_main.png
- dataset_audit_report.json

## Profiling (1 image BCCD, pipeline complet)

| Module | Temps moyen (ms) | FPS |
|--------|------------------|-----|
| M1 | 26,3 | 38,1 |
| M2 | 226,9 | 4,4 |
| M3 | 19,3 | 51,8 |
| M4 | 363,6 | 2,8 |

## Resultats cles

- M1 : masque noyau = 13 290 px (3 lobes), robuste a l'image sombre.
- M4 : IoU Otsu vs verite terrain BBBC038 = 0,698 (polarite BINARY).
- M5 : F1 macro = 0,972 (test), 0,977 (CV). Classes Platelets / RBC / WBC.
- M6 : vitesse HeLa ~ 41-44 um/h.

## Livraison

Archive : `M2_IABD_Projet5_PALI_PALAKIYEM_Samuel/` avec README.md,
requirements.txt, audit_dataset.py, pipeline_m1_to_m6.py, train_eval_m5.py,
demo_main.py, outputs/, Rapport_Recherche_Projet5_PALI_PALAKIYEM_Samuel.pdf.