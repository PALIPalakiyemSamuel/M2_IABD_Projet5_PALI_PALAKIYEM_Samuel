"""Generate Rapport_Recherche_Projet5_PALI_PALAKIYEM_Samuel.pdf."""

import os
from fpdf import FPDF

OUT = "outputs"
PDF_NAME = "Rapport_Recherche_Projet5_PALI_PALAKIYEM_Samuel.pdf"

pdf = FPDF()
pdf.set_auto_page_break(auto=True, margin=15)
pdf.set_margins(15, 15, 15)

def title(text, size=16):
    pdf.set_font("Helvetica", "B", size)
    pdf.cell(0, 10, text, ln=True)
    pdf.ln(2)

def h2(text):
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 8, text, ln=True)
    pdf.ln(1)

def para(text):
    pdf.set_font("Helvetica", "", 11)
    pdf.set_x(pdf.l_margin)
    pdf.multi_cell(180, 6, text)
    pdf.ln(1)

def bullet(text):
    pdf.set_font("Helvetica", "", 11)
    pdf.set_x(pdf.l_margin)
    pdf.multi_cell(180, 6, "- " + text)

def img(path, w=170, caption=None):
    if not os.path.exists(path):
        para("[figure manquante: " + path + "]")
        return
    pdf.image(path, x=15, w=w)
    pdf.ln(2)
    if caption:
        pdf.set_font("Helvetica", "I", 9)
        pdf.multi_cell(0, 5, caption)
        pdf.ln(2)

def table(headers, rows, widths=None):
    if widths is None:
        widths = [190 // len(headers)] * len(headers)
    pdf.set_font("Helvetica", "B", 10)
    for h, w in zip(headers, widths):
        pdf.cell(w, 7, h, border=1)
    pdf.ln()
    pdf.set_font("Helvetica", "", 10)
    for row in rows:
        for val, w in zip(row, widths):
            pdf.cell(w, 7, str(val), border=1)
        pdf.ln()
    pdf.ln(2)

# ---------------- Title page
pdf.add_page()
pdf.set_font("Helvetica", "B", 20)
pdf.cell(0, 15, "Rapport de recherche - Projet 5", ln=True, align="C")
pdf.set_font("Helvetica", "", 14)
pdf.cell(0, 10, "Imagerie biomedicale par vision par ordinateur", ln=True, align="C")
pdf.ln(10)
pdf.set_font("Helvetica", "", 12)
pdf.cell(0, 8, "Auteur : PALI PALAKIYEM Samuel", ln=True, align="C")
pdf.cell(0, 8, "Cours : M2 IABD - Computer Vision (CCOpenCV 2026-2027)", ln=True, align="C")
pdf.cell(0, 8, "Datasets : BCCD, BBBC038, DIC-C2DH-HeLa", ln=True, align="C")
pdf.ln(10)
pdf.set_font("Helvetica", "I", 10)
pdf.multi_cell(0, 6, "Pipeline complet M1->M6 : couleur/histogrammes, pre-traitement, "
                     "formes, segmentation, classification SVM, mouvement. "
                     "Metriques, profiling et questions de recherche.")

# ---------------- 1. Introduction
pdf.add_page()
title("1. Introduction")
para("Ce rapport presente un pipeline de vision par ordinateur pour l'imagerie "
     "biomedicale. Trois datasets officiels sont utilises : BCCD (frottis "
     "sanguins), BBBC038 (noyaux cellulaires) et DIC-C2DH-HeLa (sequence "
     "temporelle). Le pipeline comporte six modules M1 a M6, une "
     "classification M5 (SVM) et une analyse de mouvement M6.")
para("Plan : (2) datasets et audit, (3) M1 couleur, (4) M2 pre-traitement, "
     "(5) M3 formes, (6) M4 segmentation, (7) M5 classification, "
     "(8) M6 mouvement, (9) profiling, (10) conclusion.")

# ---------------- 2. Datasets et audit
title("2. Datasets et audit")
table(["Dataset", "Images", "Resolution", "Lum. moy.", "Ecart-type", "SHA-256 (8c)"],
      [["BCCD", "364", "640x480", "182,07", "20,91", "e1dcc488"],
       ["BBBC038", "670", "256x256", "50,69", "19,37", "e837ea0f"],
       ["DIC-C2DH-HeLa", "84", "512x512", "119,30", "10,37", "8aac389f"]])
para("Les trois datasets sont VERIFIED (integrite SHA-256). Audit : "
     "audit_dataset.py -> outputs/dataset_audit_report.json.")

# ---------------- 3. M1
title("3. Module M1 - Couleur et histogrammes")
para("Espaces couleur gray / HSV / Lab. Masque du noyau par inRange en Lab "
     "avec les bornes calibrees : lower=(0,139,80), upper=(165,165,118). "
     "Histogramme 2D des couples (a*, b*) sur 64x64, normalise.")
img(os.path.join(OUT, "M1_lab_channels.png"), 160,
    "M1_lab_channels.png : original | canal a* | canal b*.")
img(os.path.join(OUT, "M1_lab_mask.png"), 160,
    "M1_lab_mask.png : masque noyau (3 lobes, 13 290 px).")
para("Resultat : masque = 13 290 px (3 lobes du noyau), robuste a une image "
     "assombrie (100 % du noyau retrouve).")

# ---------------- 4. M2
title("4. Module M2 - Pre-traitement")
para("Flat-field (division par fond gaussien sigma=50), CLAHE (clip 2,5, "
     "tuiles 8x8), median (5), morphologie (ouverture+fermeture, noyau "
     "elliptique 5x5). Le vignettage est corrige : centre 168,3 vs coin 170,1.")
img(os.path.join(OUT, "M2_flatfield_clahe.png"), 170,
    "M2_flatfield_clahe.png : original | fond | flat-field | CLAHE | median | morpho.")

# ---------------- 5. M3
title("5. Module M3 - Formes et detection")
para("HoughCircles (param2=40), contours (findContours), circularite "
     "(4*pi*A/P^2), moments Hu. Les globules rouges ont une circularite ~0,8, "
     "le noyau lobé ~0,3-0,6.")
img(os.path.join(OUT, "M3_planche.png"), 170,
    "M3_planche.png : original | Otsu | contours (vert) + Hough (rouge).")

# ---------------- 6. M4
title("6. Module M4 - Segmentation")
para("Otsu + distance transform + watershed + k-means K=3. Sur BBBC038, "
     "Otsu (polarite BINARY, fond sombre) donne IoU = 0,698 vs verite terrain. "
     "Watershed separe 14-15 cellules.")
img(os.path.join(OUT, "M4_watershed_kmeans.png"), 170,
    "M4_watershed_kmeans.png : enhanced | Otsu | distance | foreground | watershed | k-means.")
img(os.path.join(OUT, "M4_bbbc038_iou.png"), 170,
    "M4_bbbc038_iou.png : image | verite terrain | segmentation Otsu.")

# ---------------- 7. M5
title("7. Module M5 - Classification")
para("Vecteur hybride de dimension 2285 : HOG 1764 + HSV 256 + Lab 256 + "
     "forme 2 + Hu 7. SVM RBF avec GridSearchCV (C, gamma) et "
     "StratifiedKFold (5 folds), scoring f1_macro.")
para("Resultats : CV f1_macro = 0,9766 ; test f1_macro = 0,9724. "
     "Classes : Platelets (F1 0,970), RBC (0,981), WBC (0,966).")
img(os.path.join(OUT, "M5_exemples_crops.png"), 150,
    "M5_exemples_crops.png : 4 crops par classe.")
img(os.path.join(OUT, "confusion_matrix_m5.png"), 120,
    "confusion_matrix_m5.png : matrice de confusion (test).")

# ---------------- 8. M6
title("8. Module M6 - Mouvement")
para("MOG2 (soustraction de fond), Lucas-Kanade (flot sparse), Farneback "
     "(flot dense). Vitesse HeLa ~ 41-44 um/h (calibration 0,645 um/px, "
     "5 min/frame).")
img(os.path.join(OUT, "M6_optical_flow.png"), 170,
    "M6_optical_flow.png : frame t | MOG2 | Lucas-Kanade | Farneback.")

# ---------------- 9. Profiling
title("9. Profiling et performance")
table(["Module", "Temps moyen (ms)", "FPS"],
      [["M1", "26,3", "38,1"],
       ["M2", "226,9", "4,4"],
       ["M3", "19,3", "51,8"],
       ["M4", "363,6", "2,8"]])
para("Goulot d'etranglement : M4 (watershed) a 363,6 ms par image.")

# ---------------- 10. Conclusion
title("10. Conclusion et perspectives")
para("Le pipeline M1->M6 est fonctionnel et valide sur les trois datasets. "
     "La classification M5 atteint F1 macro 0,972. Limites : k-means faible "
     "sur images couleur BCCD, MOG2 sensible a l'historique. Perspectives : "
     "deep learning, tracking multi-frames, amelioration du comptage.")

# ---------------- Questions de recherche
pdf.add_page()
title("Questions de recherche")
qs = [
 "Q1 (M1) : L'espace Lab separe-t-il mieux le noyau que HSV sur BCCD ? "
 "Hypothese : oui, le canal a* isole le violet/bleu. Metrique : IoU du masque.",
 "Q2 (M2) : Le flat-field ameliore-t-il le score d'Otsu (M4) sur images vignettees ? "
 "Hypothese : oui. Metrique : IoU avant/apres sur BBBC038.",
 "Q3 (M3) : La circularite separe-t-elle globules rouges du noyau lobe ? "
 "Hypothese : oui, seuil ~0,75. Metrique : F1 binaire.",
 "Q4 (M4) : Watershed ameliore-t-il le comptage vs Otsu seul ? "
 "Hypothese : oui sur cellules qui se touchent. Metrique : erreur de comptage.",
 "Q5 (M5) : Le vecteur hybride depasse-t-il HOG seul ? "
 "Hypothese : oui, la couleur distingue les granulations. Metrique : F1 macro.",
 "Q6 (M6) : Farneback est-il plus precis que Lucas-Kanade pour la vitesse ? "
 "Hypothese : LK plus rapide, Farneback plus robuste. Metrique : erreur vs GT.",
]
for q in qs:
    bullet(q)

# ---------------- Demo figure
pdf.add_page()
title("Demonstration complete")
img(os.path.join(OUT, "demo_main.png"), 170,
    "demo_main.png : pipeline complet M1->M6 sur une image BCCD.")

pdf.output(PDF_NAME)
print("PDF genere :", PDF_NAME)
