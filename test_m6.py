import cv2
import numpy as np
import matplotlib.pyplot as plt

# --- Calibration (Cell Tracking Challenge DIC-C2DH-HeLa) ---
UM_PER_PX = 0.645      # micrometers per pixel (adjust if your notes say otherwise)
DT_SECONDS = 300       # time between two frames (5 min). Adjust if needed.

# Use t005 -> t006 with a short history so MOG2 learns the background
hist_frames = [f"datasets/DIC-C2DH-HeLa/01/t{i:03d}.tif" for i in range(6)]
a = cv2.imread(hist_frames[-2], cv2.IMREAD_GRAYSCALE)   # frame t
b = cv2.imread(hist_frames[-1], cv2.IMREAD_GRAYSCALE)   # frame t+1
print("frames:", a.shape, a.dtype)

# 1) MOG2 background subtraction (feed history first)
mog = cv2.createBackgroundSubtractorMOG2(history=10, varThreshold=10, detectShadows=True)
for hf in hist_frames[:-2]:
    mog.apply(cv2.imread(hf, cv2.IMREAD_GRAYSCALE))
fg = mog.apply(a)
fg = mog.apply(b)
_, fg = cv2.threshold(fg, 128, 255, cv2.THRESH_BINARY)
print("foreground pixels:", int((fg > 0).sum()))

# 2) Lucas-Kanade sparse flow
pts = cv2.goodFeaturesToTrack(a, maxCorners=200, qualityLevel=0.01,
                              minDistance=8, blockSize=7)
lk_pts, st, err = cv2.calcOpticalFlowPyrLK(a, b, pts, None,
                                           winSize=(21, 21), maxLevel=3,
                                           criteria=(cv2.TERM_CRITERIA_EPS |
                                                     cv2.TERM_CRITERIA_COUNT, 30, 0.01))
good = st.flatten() == 1
p0 = pts[good].reshape(-1, 2)
p1 = lk_pts[good].reshape(-1, 2)
disp = p1 - p0
print("LK tracked points:", len(p0))
if len(p0) > 0:
    mean_px = float(np.linalg.norm(disp, axis=1).mean())
    speed_umh = mean_px * UM_PER_PX / DT_SECONDS * 3600.0
    print(f"mean displacement: {mean_px:.2f} px | speed: {speed_umh:.2f} um/h")

# draw LK tracks
vis_lk = cv2.cvtColor(b, cv2.COLOR_GRAY2BGR)
for (x0, y0), (x1, y1) in zip(p0, p1):
    cv2.arrowedLine(vis_lk, (int(x0), int(y0)), (int(x1), int(y1)),
                    (0, 0, 255), 1, tipLength=0.3)

# 3) Farneback dense flow
flow = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 15, 3, 5, 1.2, 0)
mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
hsv = np.zeros((a.shape[0], a.shape[1], 3), dtype=np.uint8)
hsv[..., 0] = ang * 180 / np.pi / 2
hsv[..., 1] = 255
hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)
farne = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
print("Farneback mean mag:", round(float(mag.mean()), 3))

# Planche
fig, ax = plt.subplots(2, 2, figsize=(14, 14))
ax[0,0].imshow(a, cmap="gray");              ax[0,0].set_title("Frame t")
ax[0,1].imshow(fg, cmap="gray");             ax[0,1].set_title("MOG2 foreground")
ax[1,0].imshow(cv2.cvtColor(vis_lk, cv2.COLOR_BGR2RGB)); ax[1,0].set_title("Lucas-Kanade")
ax[1,1].imshow(cv2.cvtColor(farne, cv2.COLOR_BGR2RGB));   ax[1,1].set_title("Farneback")
for a_ in ax.flat: a_.axis("off")
plt.tight_layout()
plt.savefig("outputs/M6_optical_flow.png", dpi=120)
print("Sauvegarde: outputs/M6_optical_flow.png")