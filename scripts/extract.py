"""Per-frame perception for one egocentric clip.

Outputs <out>/<clip>.npz with, per processed frame:
  t, K (pixel intrinsics @1280x720), hand 2D/3D landmarks (camera frame, metres),
  table plane, wall plane, saucer centre, and a coarse 3D point map for later object reasoning.
"""
import sys, os, time
import numpy as np, cv2, torch
import mediapipe as mp
from mediapipe.tasks.python import vision, BaseOptions
from moge.model.v2 import MoGeModel

W, H = 1280, 720
PALM = [0, 1, 5, 9, 13, 17]


def ransac_plane(pts, thr=0.008, iters=300, rng=np.random.default_rng(0)):
    best, best_in = None, None
    if len(pts) < 50:
        return None, None
    for _ in range(iters):
        s = pts[rng.choice(len(pts), 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0]); nn = np.linalg.norm(n)
        if nn < 1e-9:
            continue
        n /= nn; d = -n @ s[0]
        inl = np.abs(pts @ n + d) < thr
        if best_in is None or inl.sum() > best_in.sum():
            best, best_in = (n, d), inl
    q = pts[best_in]; c = q.mean(0)
    n = np.linalg.svd(q - c)[2][-1]; d = -n @ c          # least-squares refit on inliers
    return np.r_[n, d], best_in


def kabsch(A, B):
    """R,t minimising |R A + t - B| (rows are points)."""
    ca, cb = A.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, cb - R @ ca


def sample_patch(P, M, u, v, r=4):
    u0, u1 = max(int(u) - r, 0), min(int(u) + r + 1, W); v0, v1 = max(int(v) - r, 0), min(int(v) + r + 1, H)
    p = P[v0:v1, u0:u1][M[v0:v1, u0:u1]]
    return np.median(p, 0) if len(p) else np.full(3, np.nan)


def find_saucer(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (0, 150, 110), (10, 255, 255)) | cv2.inRange(hsv, (170, 150, 110), (180, 255, 255))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    for c in cs:
        a = cv2.contourArea(c)
        if a < 800 or len(c) < 20:
            continue
        (cx, cy), (ma, mi), ang = cv2.fitEllipse(c)
        fill = a / (np.pi * ma * mi / 4 + 1e-6)          # 1.0 for a full ellipse; partial when occluded
        if best is None or a > best[-1]:
            best = (cx, cy, ma, mi, ang, fill, a)
    return best


def main(video, out_npz, moge_id, stride):
    cap = cv2.VideoCapture(video)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); fps = cap.get(cv2.CAP_PROP_FPS)
    lm = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path="/models/hand_landmarker.task"),
        running_mode=vision.RunningMode.VIDEO, num_hands=2,
        min_hand_detection_confidence=0.3, min_hand_presence_confidence=0.3, min_tracking_confidence=0.3))
    model = MoGeModel.from_pretrained(moge_id).cuda().eval().half()
    vy, vx = np.mgrid[0:H:8, 0:W:8]
    rec = {k: [] for k in ["t", "K", "table", "wall", "saucer_px", "saucer_xyz", "saucer_fill",
                           "hand_present", "hand_score", "hand_uv", "hand_xyz", "hand_xyz_depth", "coarse"]}
    t0 = time.time(); fi = -1
    while True:
        ok, bgr = cap.read(); fi += 1
        if not ok:
            break
        if fi % stride:
            continue
        bgr = cv2.resize(bgr, (W, H), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        ts = fi / fps
        res = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), int(ts * 1000))
        with torch.no_grad():
            o = model.infer(torch.tensor(rgb, device="cuda").permute(2, 0, 1).half() / 255, use_fp16=True)
        P = o["points"].float().cpu().numpy(); M = o["mask"].cpu().numpy() & np.isfinite(P).all(-1)
        K = o["intrinsics"].float().cpu().numpy() * np.array([[W], [H], [1]])

        # --- hands (index 0 = right, 1 = left) ---
        present = np.zeros(2, bool); score = np.zeros(2); uvs = np.full((2, 21, 2), np.nan)
        xyz = np.full((2, 21, 3), np.nan); xyz_d = np.full((2, 21, 3), np.nan)
        hand_mask = np.zeros((H, W), np.uint8)
        for h, wl, hd in zip(res.hand_landmarks, res.hand_world_landmarks, res.handedness):
            k = 0 if hd[0].category_name == "Right" else 1
            if present[k] and hd[0].score <= score[k]:
                continue
            uv = np.array([[p.x * W, p.y * H] for p in h]); world = np.array([[p.x, p.y, p.z] for p in wl])
            d3 = np.array([sample_patch(P, M, u, v) for u, v in np.clip(uv, 0, [W - 1, H - 1])])
            ok_palm = [j for j in PALM if np.isfinite(d3[j]).all() and 0 <= uv[j, 0] < W and 0 <= uv[j, 1] < H]
            if len(ok_palm) >= 4:
                R, t = kabsch(world[ok_palm], d3[ok_palm])
                xyz[k] = world @ R.T + t
            present[k], score[k], uvs[k], xyz_d[k] = True, hd[0].score, uv, d3
            cv2.fillConvexPoly(hand_mask, cv2.convexHull(uv.astype(np.int32)), 1)
        hand_mask = cv2.dilate(hand_mask, np.ones((41, 41), np.uint8))

        # --- table plane: RANSAC on coarse grid, ignoring hands ---
        g = P[vy, vx]; gm = M[vy, vx] & (hand_mask[vy, vx] == 0)
        table, inl = ransac_plane(g[gm].reshape(-1, 3))
        if table is not None and table[3] < 0:           # orient normal toward camera (camera at origin above table)
            table = -table
        wall = np.full(4, np.nan)
        if table is not None:
            h_above = g @ table[:3] + table[3]
            cand = gm & (h_above > 0.04) & (vy < H * 0.3)
            cp = g[cand]
            if len(cp) > 80:
                wpl, winl = ransac_plane(cp, thr=0.01)
                if wpl is not None and abs(wpl[:3] @ table[:3]) < 0.35 and winl.mean() > 0.5:
                    wall = wpl
        else:
            table = np.full(4, np.nan)

        # --- saucer ---
        s = find_saucer(bgr); spx = np.full(5, np.nan); sxyz = np.full(3, np.nan); sfill = 0.0
        if s is not None and np.isfinite(table).all():
            spx = np.array(s[:5]); sfill = s[5]
            ray = np.linalg.inv(K) @ np.array([s[0], s[1], 1.0])
            lam = -table[3] / (table[:3] @ ray)
            sxyz = lam * ray

        for kk, vv in zip(rec, [ts, K, table, wall, spx, sxyz, sfill, present, score, uvs, xyz, xyz_d,
                                P[4::8, 4::8].astype(np.float16)]):
            rec[kk].append(vv)
        if len(rec["t"]) % 50 == 0:
            print(f"{os.path.basename(video)} {fi}/{n} {(time.time() - t0) / len(rec['t']):.2f}s/frame", flush=True)
    np.savez_compressed(out_npz, fps_src=fps, stride=stride, **{k: np.array(v) for k, v in rec.items()})
    print("saved", out_npz, len(rec["t"]), "frames", flush=True)


if __name__ == "__main__":
    video, out_npz = sys.argv[1], sys.argv[2]
    main(video, out_npz, sys.argv[3] if len(sys.argv) > 3 else "Ruicheng/moge-2-vitl-normal",
         int(sys.argv[4]) if len(sys.argv) > 4 else 2)
