"""MasterVisionPipelineM1toM6 : pipeline CV pour le Projet 5.

Modules :
  M1 - espaces couleur + histogramme 2D
  M2 - flat-field + CLAHE + median + morphologie
  M3 - HoughCircles + contours + circularite + Hu
  M4 - Otsu + distance + watershed + k-means
  M5 - features hybrides (HOG+couleur+forme) + SVM
  M6 - MOG2 + Lucas-Kanade + Farneback + vitesse

ProfilingMetrics mesure les temps (ms) et le FPS de chaque etape.
"""

import time
import cv2
import numpy as np


class ProfilingMetrics:
    """Mesure le temps d'execution de chaque etape du pipeline."""

    def __init__(self):
        self.records = {}   # name -> list of ms
        self._start = None
        self._name = None

    def start(self, name):
        self._name = name
        self._start = time.perf_counter()

    def stop(self):
        if self._start is None:
            return None
        ms = (time.perf_counter() - self._start) * 1000.0
        self.records.setdefault(self._name, []).append(ms)
        self._start = None
        return ms

    def record(self, name, ms):
        self.records.setdefault(name, []).append(float(ms))

    def mean_ms(self, name):
        vals = self.records.get(name, [])
        return float(np.mean(vals)) if vals else 0.0

    def fps(self, name):
        m = self.mean_ms(name)
        return 1000.0 / m if m > 0 else 0.0

    def summary(self):
        lines = []
        for name in self.records:
            lines.append(f"{name:32s} mean={self.mean_ms(name):8.2f} ms  "
                         f"FPS={self.fps(name):6.2f}  n={len(self.records[name])}")
        return "\n".join(lines)


class MasterVisionPipelineM1toM6:
    """Pipeline complet M1 -> M6."""

    # Bornes Lab finales (calibrees sur BloodImage_00000.jpg)
    LOWER_NUCLEUS = (0, 139, 80)
    UPPER_NUCLEUS = (165, 165, 118)

    def __init__(self, profiler=None):
        self.profiler = profiler if profiler is not None else ProfilingMetrics()
        self.m1 = None
        self.m2 = None
        self.m3 = None
        self.m4 = None
        self.m5 = None
        self.m6 = None

    # ---------- M1 ----------
    def step_m1_color_and_histograms(self, frame_bgr):
        """Espaces couleur + masque noyau + histogramme 2D (a*, b*)."""
        if self.profiler:
            self.profiler.start("M1")
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
        L, a, b = cv2.split(lab)

        lower = np.array(self.LOWER_NUCLEUS, dtype=np.uint8)
        upper = np.array(self.UPPER_NUCLEUS, dtype=np.uint8)
        mask_nuclei = cv2.inRange(lab, lower, upper)

        hist2d = cv2.calcHist([lab], [1, 2], mask_nuclei, [64, 64],
                               [0, 256, 0, 256])
        cv2.normalize(hist2d, hist2d, 0, 1, cv2.NORM_MINMAX)

        result = {
            "gray": gray,
            "hsv": hsv,
            "lab": lab,
            "L": L, "a": a, "b": b,
            "mask_nuclei": mask_nuclei,
            "hist2d": hist2d,
            "lower": self.LOWER_NUCLEUS,
            "upper": self.UPPER_NUCLEUS,
        }
        self.m1 = result
        if self.profiler:
            self.profiler.stop()
        return result

    # ---------- M2 ----------
    def step_m2_preprocessing_and_morphology(self, m1_data):
        """Flat-field + CLAHE + median + morphologie."""
        if self.profiler:
            self.profiler.start("M2")
        gray = m1_data["gray"]
        fond = cv2.GaussianBlur(gray, (0, 0), sigmaX=50)
        flat = cv2.divide(gray, fond, scale=float(np.mean(fond)))
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        enhanced = clahe.apply(flat)
        denoised = cv2.medianBlur(enhanced, 5)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        opened = cv2.morphologyEx(denoised, cv2.MORPH_OPEN, k)
        closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, k)

        result = {"flat": flat, "enhanced_gray": denoised,
                  "morph": closed, "kernel": k}
        self.m2 = result
        if self.profiler:
            self.profiler.stop()
        return result

    # ---------- M3 ----------
    def step_m3_shape_detection_and_descriptors(self, m2_data):
        """HoughCircles + contours + circularite + moments Hu."""
        if self.profiler:
            self.profiler.start("M3")
        enh = m2_data["enhanced_gray"]
        morph = m2_data["morph"]
        circles = cv2.HoughCircles(enh, cv2.HOUGH_GRADIENT, dp=1.2,
                                   minDist=20, param1=50, param2=40,
                                   minRadius=15, maxRadius=35)
        _, thr = cv2.threshold(morph, 0, 255,
                               cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        cnts, _ = cv2.findContours(thr, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
        desc = []
        for c in cnts:
            area = cv2.contourArea(c)
            peri = cv2.arcLength(c, True)
            if peri == 0 or area < 50:
                continue
            circ = 4 * np.pi * area / (peri * peri)
            hu = cv2.HuMoments(cv2.moments(c)).flatten()
            desc.append({"contour": c, "area": area, "perimeter": peri,
                         "circularity": circ, "hu": hu})
        result = {"circles": circles, "contours": cnts,
                  "descriptors": desc, "threshold": thr}
        self.m3 = result
        if self.profiler:
            self.profiler.stop()
        return result

    # ---------- M4 ----------
    def step_m4_segmentation_and_clustering(self, m2_data, bgr, gt_mask=None):
        """Otsu + distance + watershed + k-means K=3 + IoU."""
        if self.profiler:
            self.profiler.start("M4")
        enh = m2_data["enhanced_gray"]
        _, thr = cv2.threshold(enh, 0, 255,
                               cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        dist = cv2.distanceTransform(thr, cv2.DIST_L2, 5)
        sure_fg = (dist > 0.5 * dist.max()).astype(np.uint8) * 255
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        sure_bg = cv2.dilate(thr, k, iterations=3)
        unknown = cv2.subtract(sure_bg, sure_fg)
        n, markers = cv2.connectedComponents(sure_fg)
        markers = markers + 1
        markers[unknown == 255] = 0
        markers = cv2.watershed(bgr, markers.astype(np.int32))

        Z = bgr.reshape(-1, 3).astype(np.float32)
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
        _, labels, centers = cv2.kmeans(Z, 3, None, crit, 10,
                                        cv2.KMEANS_RANDOM_CENTERS)
        km = labels.reshape(bgr.shape[:2]).astype(np.uint8)

        iou_val = None
        if gt_mask is not None:
            inter = np.logical_and(thr > 0, gt_mask > 0).sum()
            union = np.logical_or(thr > 0, gt_mask > 0).sum()
            iou_val = float(inter / union) if union else 0.0

        result = {"threshold": thr, "distance": dist, "markers": markers,
                  "kmeans": km, "centers": centers, "iou": iou_val}
        self.m4 = result
        if self.profiler:
            self.profiler.stop()
        return result

    # ---------- M5 ----------
    def step_m5_classification_features(self, crops_bgr):
        """Vecteur hybride HOG + couleur + forme pour une liste de crops."""
        if self.profiler:
            self.profiler.start("M5")
        # HOG manuel (cv2.HOGDescriptor indisponible dans ce build)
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

        def one(patch):
            h = hog_features(cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY))
            hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
            lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB)
            hsv_hist = cv2.calcHist([hsv], [0, 1], None, [16, 16],
                                    [0, 180, 0, 256]).flatten()
            lab_hist = cv2.calcHist([lab], [1, 2], None, [16, 16],
                                    [0, 256, 0, 256]).flatten()
            gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
            _, m = cv2.threshold(gray, 0, 255,
                                 cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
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

        feats = [one(c) for c in crops_bgr]
        result = {"features": np.array(feats),
                  "dim": feats[0].shape[0] if feats else 0}
        self.m5 = result
        if self.profiler:
            self.profiler.stop()
        return result

    # ---------- M6 ----------
    def step_m6_motion_and_speed(self, frame_prev, frame_curr,
                                 um_per_px=0.645, dt_seconds=300):
        """MOG2 + Lucas-Kanade + Farneback + vitesse um/h."""
        if self.profiler:
            self.profiler.start("M6")
        mog = cv2.createBackgroundSubtractorMOG2(history=10, varThreshold=10,
                                                 detectShadows=True)
        mog.apply(frame_prev)
        fg = mog.apply(frame_curr)
        _, fg = cv2.threshold(fg, 128, 255, cv2.THRESH_BINARY)

        pts = cv2.goodFeaturesToTrack(frame_prev, maxCorners=200,
                                      qualityLevel=0.01, minDistance=8,
                                      blockSize=7)
        lk_pts, st, _ = cv2.calcOpticalFlowPyrLK(
            frame_prev, frame_curr, pts, None, winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
        good = (st is not None) and (st.flatten() == 1)
        p0 = pts[good].reshape(-1, 2) if (pts is not None and good.any()) \
            else np.zeros((0, 2))
        p1 = lk_pts[good].reshape(-1, 2) if (lk_pts is not None and good.any()) \
            else np.zeros((0, 2))
        disp = p1 - p0
        mean_px = float(np.linalg.norm(disp, axis=1).mean()) if len(p0) else 0.0
        speed = mean_px * um_per_px / dt_seconds * 3600.0

        flow = cv2.calcOpticalFlowFarneback(frame_prev, frame_curr, None, 0.5, 3,
                                           15, 3, 5, 1.2, 0)

        result = {"foreground": fg, "tracks": (p0, p1), "flow": flow,
                  "mean_px": mean_px, "speed_umh": speed}
        self.m6 = result
        if self.profiler:
            self.profiler.stop()
        return result

    # ---------- run ----------
    def run(self, frame_bgr, crops_bgr=None, frame_prev=None, frame_curr=None):
        m1 = self.step_m1_color_and_histograms(frame_bgr)
        m2 = self.step_m2_preprocessing_and_morphology(m1)
        m3 = self.step_m3_shape_detection_and_descriptors(m2)
        m4 = self.step_m4_segmentation_and_clustering(m2, frame_bgr)
        if crops_bgr is not None:
            m5 = self.step_m5_classification_features(crops_bgr)
        if frame_prev is not None and frame_curr is not None:
            m6 = self.step_m6_motion_and_speed(frame_prev, frame_curr)
        return self.profiler.summary()


if __name__ == "__main__":
    import os
    path = "datasets/BCCD_Dataset-master/BCCD/JPEGImages/BloodImage_00000.jpg"
    frame = cv2.imread(path, cv2.IMREAD_COLOR)
    pipe = MasterVisionPipelineM1toM6()
    print(pipe.run(frame))
    print("M1 mask pixels:", int((pipe.m1["mask_nuclei"] > 0).sum()))
    print("M3 contours:", len(pipe.m3["contours"]))
    print("M4 IoU:", pipe.m4["iou"])
