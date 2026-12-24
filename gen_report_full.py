"""Generate a comprehensive professional PDF report for Projet 5."""

import os
from fpdf import FPDF

OUT = "outputs"
PDF_NAME = "Rapport_Professionnel_Projet5_PALI_PALAKIYEM_Samuel.pdf"

pdf = FPDF()
pdf.set_auto_page_break(auto=True, margin=15)
pdf.set_margins(15, 15, 15)

def setx():
    pdf.set_x(pdf.l_margin)

def title(text, size=16):
    pdf.set_font("Helvetica", "B", size)
    setx()
    pdf.cell(180, 10, text, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)

def h2(text):
    pdf.set_font("Helvetica", "B", 13)
    setx()
    pdf.cell(180, 8, text, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(1)

def h3(text):
    pdf.set_font("Helvetica", "B", 11)
    setx()
    pdf.cell(180, 7, text, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(1)

def para(text):
    pdf.set_font("Helvetica", "", 10.5)
    setx()
    pdf.multi_cell(180, 6, text)
    pdf.ln(1)

def bullet(text):
    pdf.set_font("Helvetica", "", 10.5)
    setx()
    pdf.multi_cell(180, 6, "- " + text)

def code(text):
    pdf.set_font("Courier", "", 9)
    setx()
    pdf.multi_cell(180, 5, text)
    pdf.ln(1)
    pdf.set_font("Helvetica", "", 10.5)

def img(path, w=170, caption=None):
    if not os.path.exists(path):
        para("[figure manquante: " + os.path.basename(path) + "]")
        return
    pdf.image(path, x=15, w=w)
    pdf.ln(2)
    if caption:
        pdf.set_font("Helvetica", "I", 9)
        setx()
        pdf.multi_cell(180, 5, caption)
        pdf.ln(2)
        pdf.set_font("Helvetica", "", 10.5)

def table(headers, rows, widths=None):
    if widths is None:
        widths = [180 // len(headers)] * len(headers)
    pdf.set_font("Helvetica", "B", 9.5)
    setx()
    for h, w in zip(headers, widths):
        pdf.cell(w, 7, h, border=1)
    pdf.ln()
    pdf.set_font("Helvetica", "", 9.5)
    for row in rows:
        setx()
        for val, w in zip(row, widths):
            pdf.cell(w, 7, str(val), border=1)
        pdf.ln()
    pdf.ln(2)

# ================= Title page
pdf.add_page()
pdf.set_font("Helvetica", "B", 22)
setx()
pdf.cell(180, 15, "Rapport professionnel - Projet 5", new_x="LMARGIN", new_y="NEXT", align="C")
pdf.set_font("Helvetica", "", 14)
setx()
pdf.cell(180, 10, "Imagerie biomedicale par vision par ordinateur", new_x="LMARGIN", new_y="NEXT", align="C")
pdf.ln(12)
pdf.set_font("Helvetica", "", 12)
for line in ["Auteur : PALI PALAKIYEM Samuel",
             "Cours : M2 IABD - Computer Vision (CCOpenCV 2026-2027)",
             "Projet : M2_IABD_Projet5_PALI_PALAKIYEM_Samuel",
             "Datasets : BCCD, BBBC038, DIC-C2DH-HeLa",
             "Livrable : code M1-M6, train_eval_m5.py, demo_main.py, rapport PDF"]:
    setx()
    pdf.cell(180, 8, line, new_x="LMARGIN", new_y="NEXT", align="C")
pdf.ln(8)
pdf.set_font("Helvetica", "I", 10)
setx()
pdf.multi_cell(180, 6, "Document de synthese : tout ce qui a ete realise dans le projet "
                       "(VS Code) et guide explicatif fichier par fichier.")

# ================= 1. Vue d'ensemble
pdf.add_page()
title("1. Vue d'ensemble du projet")
para("Objectif : construire un pipeline de vision par ordinateur pour l'imagerie "
     "biomedicale, valide sur trois datasets officiels. Le pipeline comporte six "
     "modules (M1 a M6), une classification par SVM (M5) et une analyse de "
     "mouvement (M6).")
para("Phases realisees :")
bullet("Phase 0-1 : installation, verification des datasets, environnement Python.")
bullet("Phase 2 : audit des datasets (SHA-256, statistiques).")
bullet("Phase 3 : modules M1 a M6 (ecriture et tests).")
bullet("Phase 4 : pipeline_m1_to_m6.py, train_eval_m5.py, demo_main.py.")
bullet("Phase 5 : rapport PDF et documentation.")

# ================= 2. Environnement
title("2. Environnement et installation")
para("Python 3.12, venv dans .venv. Dependances : opencv-python 4.x (build 5.1.0), "
     "numpy, scikit-learn 1.10, matplotlib, joblib, fpdf2. Le projet a ete deplace "
     "de OneDrive vers C:\\Projets\\... pour eviter la limite MAX_PATH (260 car.).")
code("python -m venv .venv\n.\\.venv\\Scripts\\Activate.ps1\npip install -r requirements.txt")

# ================= 3. Datasets
title("3. Datasets et audit")
table(["Dataset", "Images", "Resolution", "Lum. moy.", "Ecart-type"],
      [["BCCD", "364", "640x480", "182,07", "20,91"],
       ["BBBC038", "670", "256x256", "50,69", "19,37"],
       ["DIC-C2DH-HeLa", "84", "512x512", "119,30", "10,37"]])
para("Audit : audit_dataset.py calcule SHA-256, luminance, ecart-type par dataset. "
     "Les 3 datasets sont VERIFIED (outputs/dataset_audit_report.json).")

# ================= 4. Modules M1-M6
title("4. Modules M1 a M6")

h3("M1 - Couleur et histogrammes")
para("Espaces gray / HSV / Lab. Masque du noyau par inRange en Lab avec les bornes "
     "calibrees : lower=(0,139,80), upper=(165,165,118). Histogramme 2D (a*, b*) "
     "64x64 normalise. Resultat : 13 290 px (3 lobes), robuste a l'image sombre.")
img(os.path.join(OUT, "M1_lab_mask.png"), 120, "M1 : masque noyau (3 lobes).")

h3("M2 - Pre-traitement")
para("Flat-field (division par fond gaussien sigma=50), CLAHE (clip 2,5, tuiles 8x8), "
     "median (5), morphologie (ouverture+fermeture, noyau elliptique 5x5). "
     "Vignettage corrige : centre 168,3 vs coin 170,1.")
img(os.path.join(OUT, "M2_flatfield_clahe.png"), 150, "M2 : flat-field + CLAHE + median + morpho.")

h3("M3 - Formes et detection")
para("HoughCircles (param2=40), contours, circularite (4*pi*A/P^2), moments Hu. "
     "Globules rouges circ ~0,8, noyau lobe ~0,3-0,6. 41 contours detectes.")
img(os.path.join(OUT, "M3_planche.png"), 150, "M3 : contours (vert) + Hough (rouge).")

h3("M4 - Segmentation")
para("Otsu + distance transform + watershed + k-means K=3. Sur BBBC038, IoU Otsu "
     "vs verite terrain = 0,698 (polarite BINARY). 14-15 cellules separees.")
img(os.path.join(OUT, "M4_watershed_kmeans.png"), 150, "M4 : watershed + k-means.")

h3("M5 - Classification")
para("Vecteur hybride 2285 dims : HOG 1764 + HSV 256 + Lab 256 + forme 2 + Hu 7. "
     "SVM RBF, GridSearchCV (C=10, gamma=scale), 5-fold. CV F1 macro = 0,9766 ; "
     "test = 0,9724.")
img(os.path.join(OUT, "confusion_matrix_m5.png"), 110, "M5 : matrice de confusion.")

h3("M6 - Mouvement")
para("MOG2, Lucas-Kanade, Farneback. Vitesse HeLa ~ 41-44 um/h "
     "(0,645 um/px, 5 min/frame).")
img(os.path.join(OUT, "M6_optical_flow.png"), 150, "M6 : MOG2 | LK | Farneback.")

# ================= 5. Phase 4
title("5. Phase 4 - Pipeline, entrainement, demo")
para("pipeline_m1_to_m6.py : classe MasterVisionPipelineM1toM6 + ProfilingMetrics. "
     "Enchaine M1->M6 avec mesure ms/FPS. train_eval_m5.py : charge les crops BCCD, "
     "extrait les features, entraine le SVM, sauvegarde le modele et les metriques. "
     "demo_main.py : charge le modele, lance le pipeline complet sur une image, "
     "affiche les predictions.")
img(os.path.join(OUT, "demo_main.png"), 150, "Demo complete M1->M6.")

# ================= 6. Profiling
title("6. Profiling et performance")
table(["Module", "Temps moyen (ms)", "FPS"],
      [["M1", "26,3", "38,1"],
       ["M2", "226,9", "4,4"],
       ["M3", "19,3", "51,8"],
       ["M4", "363,6", "2,8"]])
para("Goulot : M4 (watershed) a 363,6 ms par image.")

# ================= 7. Resultats cles
title("7. Resultats cles")
table(["Metrique", "Valeur"],
      [["M1 masque noyau", "13 290 px (3 lobes)"],
       ["M4 IoU (BBBC038)", "0,698"],
       ["M4 cellules separees", "14-15"],
       ["M5 F1 macro (test)", "0,9724"],
       ["M5 F1 macro (CV)", "0,9766"],
       ["M6 vitesse HeLa", "41-44 um/h"]])

# ================= 8. Guide fichier par fichier
title("8. Guide fichier par fichier")
files = [
 ("audit_dataset.py", "Phase 2. Calcule SHA-256 et statistiques (luminance, "
  "ecart-type) par dataset. Sortie : outputs/dataset_audit_report.json."),
 ("check_datasets.py", "Verification rapide de la presence et de la taille des datasets."),
 ("pipeline_m1_to_m6.py", "Pipeline complet. Classes ProfilingMetrics et "
  "MasterVisionPipelineM1toM6. Methodes step_m1..step_m6. Methode run() pour "
  "enchainer. Bornes Lab finales integrees."),
 ("train_eval_m5.py", "Phase 4. Charge les crops BCCD (WBC/RBC/Platelets), "
  "extrait le vecteur hybride (2285 dims), entraine SVM RBF avec GridSearchCV + "
  "StratifiedKFold. Sauvegarde confusion_matrix_m5.png, classification_report_m5.json, "
  "svm_m5.joblib, M5_exemples_crops.png."),
 ("demo_main.py", "Phase 4. Charge svm_m5.joblib, lance le pipeline complet sur "
  "une image BCCD, affiche M1-M6 et les classes predites. Sortie : demo_main.png."),
 ("test_m1.py", "Test M1 : gray/hsv/lab, masque noyau, hist2d, test image sombre."),
 ("test_m2.py", "Test M2 : flat-field, CLAHE, median, morpho."),
 ("test_m3.py", "Test M3 : HoughCircles (param2=40), contours, circularite, Hu."),
 ("test_m4.py", "Test M4 : Otsu, distance, watershed, k-means, IoU sur BBBC038."),
 ("test_m5.py", "Test M5 : extraction de features sur une image, dimension 2285."),
 ("test_m6.py", "Test M6 : MOG2, Lucas-Kanade, Farneback, vitesse."),
 ("requirements.txt", "Dependances : opencv-python, numpy, scikit-learn, matplotlib, "
  "joblib, fpdf2."),
 ("README.md", "Documentation utilisateur : installation, execution, structure, "
  "resultats."),
 ("RAPPORT_OUTLINE.md", "Plan du rapport de recherche (10 sections, 6 questions)."),
 ("GUIDE_PROJET5.md", "Guide pedagogique complet (phases 0 a 8)."),
]
for name, desc in files:
    h3(name)
    para(desc)

# ================= 9. Execution
title("9. Comment executer")
code("python audit_dataset.py\npython test_m1.py  # ... test_m6.py\n"
     "python train_eval_m5.py\npython demo_main.py\npython pipeline_m1_to_m6.py")

# ================= 10. Limitations
title("10. Limitations et perspectives")
bullet("k-means faible sur images couleur BCCD (clusters proches).")
bullet("MOG2 sensible a l'historique (besoin de plusieurs frames).")
bullet("HOG implemente manuellement (cv2.HOGDescriptor absent de ce build).")
bullet("Perspectives : deep learning, tracking multi-frames, amelioration du comptage.")

# ================= 11. Questions de recherche
title("11. Questions de recherche")
qs = [
 "Q1 (M1) : Lab separe-t-il mieux le noyau que HSV ? Metrique : IoU.",
 "Q2 (M2) : Le flat-field ameliore-t-il Otsu ? Metrique : IoU avant/apres.",
 "Q3 (M3) : La circularite separe-t-elle RBC du noyau lobe ? Metrique : F1.",
 "Q4 (M4) : Watershed ameliore-t-il le comptage ? Metrique : erreur de comptage.",
 "Q5 (M5) : Le vecteur hybride depasse-t-il HOG seul ? Metrique : F1 macro.",
 "Q6 (M6) : Farneback vs Lucas-Kanade pour la vitesse ? Metrique : erreur vs GT.",
]
for q in qs:
    bullet(q)

pdf.output(PDF_NAME)
print("PDF genere :", PDF_NAME)
