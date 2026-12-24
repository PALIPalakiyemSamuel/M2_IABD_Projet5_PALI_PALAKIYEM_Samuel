import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

VALID_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def sha256_short(path, n=16):
    """Empreinte SHA-256 du contenu du fichier, gardee sur 16 caracteres."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()[:n]


def verify_and_audit_dataset(dataset_root, project_id, dataset_name, pattern="**/*"):
    root = Path(dataset_root)
    # sorted = ordre fixe, donc memes SHA sur toutes les machines
    image_files = sorted(
        p for p in root.glob(pattern)
        if p.is_file() and p.suffix.lower() in VALID_EXTS
    )

    resolutions, lum_means, lum_stds = [], [], []
    dtypes = set()
    unreadable = 0

    for p in image_files[:50]:                      # 50 premieres images
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)  # force 3 canaux BGR
        if img is None:
            unreadable += 1
            continue
        h, w, _ = img.shape
        resolutions.append((w, h))
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        lum_means.append(float(gray.mean()))
        lum_stds.append(float(gray.std()))

    raw = cv2.imread(str(image_files[0]), cv2.IMREAD_UNCHANGED) if image_files else None

    return {
        "project_id": project_id,
        "dataset_name": dataset_name,
        "dataset_root": str(root),
        "n_images": len(image_files),
        "extensions": sorted({p.suffix.lower() for p in image_files}),
        "first_image_dtype": str(raw.dtype) if raw is not None else None,
        "first_image_shape": list(raw.shape) if raw is not None else None,
        "resolution_mode": max(set(resolutions), key=resolutions.count) if resolutions else None,
        "mean_luminance": round(float(np.mean(lum_means)), 2) if lum_means else None,
        "std_contrast": round(float(np.mean(lum_stds)), 2) if lum_stds else None,
        "n_unreadable_in_sample": unreadable,
        "sha256_sample_16": {p.name: sha256_short(p) for p in image_files[:5]},
        "audit_status": "VERIFIED" if len(image_files) > 0 and unreadable == 0 else "WARNING",
    }


if __name__ == "__main__":
    reports = [
        verify_and_audit_dataset(
            "datasets/BCCD_Dataset-master/BCCD/JPEGImages", 5, "BCCD"),
        verify_and_audit_dataset(
            "datasets/stage1_train", 5, "BBBC038v1", pattern="*/images/*.png"),
        verify_and_audit_dataset(
            "datasets/DIC-C2DH-HeLa/01", 5, "CellTrackingChallenge-DIC-C2DH-HeLa"),
    ]
    Path("outputs").mkdir(exist_ok=True)
    with open("outputs/dataset_audit_report.json", "w", encoding="utf-8") as f:
        json.dump(reports, f, indent=4, ensure_ascii=False)
    print(json.dumps(reports, indent=2, ensure_ascii=False))