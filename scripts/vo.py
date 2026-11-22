"""Frame-to-frame camera motion for one clip (visual odometry).

Tracks corners on the static scene (hands masked out) with pyramidal Lucas-Kanade, lifts them to 3D with the
MoGe point map of the previous frame, and solves PnP-RANSAC for the camera motion.  Moving objects (the mug once
grasped) are rejected as RANSAC outliers.

Output <out>.npz:  R_rel (T,3,3), t_rel (T,3) with X_i = R_rel[i] @ X_{i-1} + t_rel[i] (MoGe units, camera frame),
                   inliers (T,), ok (T,)
Usage: python3 vo.py <video720.avi> <perception.npz> <out.npz>
"""
import sys
import numpy as np, cv2

video, perc, out = sys.argv[1:4]
d = np.load(perc)
K, coarse, pres, uv = d["K"], d["coarse"].astype(np.float32), d["hand_present"], d["hand_uv"]
T = len(d["t"]); H, W = 720, 1280
gh, gw = coarse.shape[1:3]

# bilinear lookup of the stride-8 point map at pixel (u, v): grid cell centres sit at 4 + 8k
def lift(P, pts):
    mx = ((pts[:, 0] - 4) / 8).astype(np.float32); my = ((pts[:, 1] - 4) / 8).astype(np.float32)
    ch = [cv2.remap(np.ascontiguousarray(P[..., k]), mx[None], my[None], cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)[0] for k in range(3)]
    return np.stack(ch, 1)

def hand_mask(i):
    m = np.full((H, W), 255, np.uint8)
    for k in range(2):
        if pres[i, k] and np.isfinite(uv[i, k]).all():
            cv2.fillConvexPoly(m, cv2.convexHull(uv[i, k].astype(np.int32)), 0)
    m = cv2.erode(m, np.ones((61, 61), np.uint8))          # generous margin: wrists / forearms
    m[int(H * 0.82):] = 0                                   # bottom band is mostly forearms
    return m

cap = cv2.VideoCapture(video)
R_rel = np.tile(np.eye(3), (T, 1, 1)); t_rel = np.zeros((T, 3)); inl = np.zeros(T, int); ok = np.zeros(T, bool)
prev = None
lk = dict(winSize=(21, 21), maxLevel=4, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
for i in range(T):
    good, frame = cap.read()
    if not good:
        break
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    g = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(g)   # bring out the faint table texture
    if prev is not None:
        m = hand_mask(i - 1) & hand_mask(i)
        p0 = cv2.goodFeaturesToTrack(prev, maxCorners=600, qualityLevel=0.005, minDistance=7, mask=m, blockSize=7)
        if p0 is not None and len(p0) >= 12:
            p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, g, p0, None, **lk)
            pb, st2, _ = cv2.calcOpticalFlowPyrLK(g, prev, p1, None, **lk)
            fb = np.linalg.norm((p0 - pb).reshape(-1, 2), axis=1)
            sel = (st.ravel() == 1) & (st2.ravel() == 1) & (fb < 1.0)
            a, b = p0.reshape(-1, 2)[sel], p1.reshape(-1, 2)[sel]
            X = lift(coarse[i - 1], a)
            v = np.isfinite(X).all(1) & (X[:, 2] > 0.05)
            if v.sum() >= 12:
                res = cv2.solvePnPRansac(X[v].astype(np.float64), b[v].astype(np.float64), K[i].astype(np.float64), None,
                                         reprojectionError=2.0, iterationsCount=300, confidence=0.999,
                                         flags=cv2.SOLVEPNP_ITERATIVE)
                if res[0] and res[3] is not None and len(res[3]) >= 10:
                    R_rel[i] = cv2.Rodrigues(res[1])[0]; t_rel[i] = res[2].ravel(); inl[i] = len(res[3]); ok[i] = True
    prev = g
np.savez_compressed(out, R_rel=R_rel, t_rel=t_rel, inliers=inl, ok=ok)
mot = np.linalg.norm(t_rel[ok], axis=1)
print(out, f"ok {ok[1:].mean():.2f}", f"median inliers {np.median(inl[ok]) if ok.any() else 0:.0f}",
      f"median step {np.median(mot) * 1000 if len(mot) else 0:.1f} mm", flush=True)
