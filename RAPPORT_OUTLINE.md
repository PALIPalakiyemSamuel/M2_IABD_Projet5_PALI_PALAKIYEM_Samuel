# Plan du rapport de recherche - Projet 5 (Imagerie biomédicale)

Fichier final : `Rapport_Recherche_Projet5_PALI_PALAKIYEM_Samuel.pdf`
Minimum : 5 questions de recherche sur au moins 4 modules, 10 sections.

## 1. Introduction
- Contexte : imagerie biomédicale, analyse de cellules.
- Objectif : pipeline CV M1->M6 sur BCCD / BBBC038 / HeLa.
- Plan du rapport.

## 2. Datasets et audit (Phase 2)
- Description BCCD, BBBC038, DIC-C2DH-HeLa.
- Tableau audit : nb images, resolution, luminance moyenne, ecart-type, SHA-256.
- Verification d'integrite : 3 datasets VERIFIED.

## 3. Module M1 - Couleur et histogrammes
- Espaces gray / HSV / Lab.
- Masque noyau : bornes Lab (0,139,80)-(165,165,118).
- Histogramme 2D (a*, b*) normalise.
- Resultat : 13 290 px, 3 lobes.

## 4. Module M2 - Pre-traitement
- Flat-field (division, sigma=50), CLAHE (2,5, 8x8), median (5), morpho (ellipse 5x5).
- Vignettage corrige : centre 168,3 vs coin 170,1.

## 5. Module M3 - Forme et detection
- HoughCircles (param2=40), contours, circularite, moments Hu.
- Separation globules rouges (circ ~0,8) vs noyau (circ ~0,3-0,6).

## 6. Module M4 - Segmentation
- Otsu + distance + watershed + k-means K=3.
- IoU vs BBBC038 = 0,698 (polarite BINARY).
- 14-15 cellules separees.

## 7. Module M5 - Classification
- Vecteur hybride 2285 dims (HOG 1764 + HSV 256 + Lab 256 + forme 2 + Hu 7).
- SVM RBF, GridSearchCV (C=10, gamma=scale), 5-fold.
- CV F1 macro 0,977 ; test 0,972.
- Matrice de confusion (Platelets/RBC/WBC).

## 8. Module M6 - Mouvement
- MOG2, Lucas-Kanade, Farneback.
- Vitesse HeLa ~ 41-44 um/h.

## 9. Profiling et performance
- Tableau ms / FPS par module (voir README).
- Goulot : M4 (363 ms).

## 10. Conclusion et perspectives
- Limites : k-means faible sur BCCD couleur, MOG2 sensible a l'historique.
- Ameliorations : deep learning, tracking multi-frames.

## Questions de recherche (minimum 5, sur au moins 4 modules)

1. M1 : L'espace Lab separe-t-il mieux le noyau que HSV sur les images BCCD ?
   Hypothese : oui, le canal a* isole le violet/bleu du noyau.
   Metrique : IoU du masque vs annotation manuelle sur 10 images.

2. M2 : Le flat-field ameliore-t-il le score d'Otsu (M4) sur les images vignettees ?
   Hypothese : oui, l'uniformisation du fond reduit les faux positifs peripheriques.
   Metrique : IoU avant/apres flat-field sur BBBC038.

3. M3 : La circularite separe-t-elle les globules rouges du noyau lobé ?
   Hypothese : oui, seuil ~0,75.
   Metrique : courbe ROC / F1 de classification binaire.

4. M4 : Watershed ameliore-t-il le comptage par rapport a Otsu seul ?
   Hypothese : oui, sur les cellules qui se touchent.
   Metrique : erreur de comptage avant/apres sur 20 images BBBC038.

5. M5 : Le vecteur hybride (HOG+couleur+forme) depasse-t-il HOG seul ?
   Hypothese : oui, la couleur distingue les granulations.
   Metrique : F1 macro avec/sans histogrammes HSV/Lab.

6. M6 (option) : Farneback est-il plus precis que Lucas-Kanade pour la vitesse ?
   Hypothese : LK plus rapide mais moins dense ; Farneback plus robuste.
   Metrique : erreur vs trajectoires manuelles (GT TRACK).

## Figures a inclure

- M1_lab_channels.png, M1_lab_mask.png
- M2_flatfield_clahe.png
- M3_planche.png
- M4_watershed_kmeans.png, M4_bbbc038_iou.png
- M5_crops_features.png, confusion_matrix_m5.png
- M6_optical_flow.png
- demo_main.png

## Metriques a reporter

- IoU M4 : 0,698 (BBBC038, Otsu BINARY).
- F1 M5 : 0,972 (test), 0,977 (CV).
- Vitesse M6 : ~41-44 um/h.
- Profiling : tableau ms/FPS.