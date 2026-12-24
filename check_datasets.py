from pathlib import Path
import cv2

DATASETS = {
    "BCCD": ("datasets/BCCD_Dataset-master/BCCD/JPEGImages", "*.jpg"),
    "BBBC038": ("datasets/stage1_train", "*/images/*.png"),
    "CellTrack": ("datasets/DIC-C2DH-HeLa/01", "*.tif"),
}

for name, (root, pattern) in DATASETS.items():
    files = sorted(Path(root).glob(pattern))
    print(f"{name}: {len(files)} fichiers")
    if files:
        img = cv2.imread(str(files[0]), cv2.IMREAD_UNCHANGED)
        if img is None:
            print(f"  ERREUR imread: {files[0]}")
        else:
            print(f"  exemple: {files[0].name} -> {img.shape}, {img.dtype}")