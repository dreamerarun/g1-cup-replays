"""Per-frame perception for one egocentric clip, v5: MediaPipe hands + Video Depth Anything (metric, Large).

Same output format as extract.py (so postprocess.py runs unchanged), with two changes:
  * depth: Metric-Video-Depth-Anything-Large (temporally consistent metric depth for the whole clip) instead of
    per-frame MoGe-2.  Intrinsics: the clip median of MoGe's per-frame estimate (from the old perception file).
  * hand pose: MediaPipe's metric 3-D hand shape (world landmarks) is placed with PnP on its own 2-D landmarks,
    so the hand's ORIENTATION reprojects exactly onto the image; VDA depth at the palm only sets its distance
    (the hand is slid along its viewing ray).  extract.py instead fitted the rotation to noisy depth samples.
Usage: python3 extract_vda.py <video720.avi> <old_perception.npz> <out.npz>
"""
import sys, os, time
import numpy as np, cv2, torch
import mediapipe as mp
from mediapipe.tasks.python import vision, BaseOptions

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extract import ransac_plane, sample_patch, find_saucer, W, H, PALM
sys.path.insert(0, "/work/models/vda_repo")
from video_depth_anything.video_depth import VideoDepthAnything

SKIN = 0.008          # MediaPipe joints sit ~8 mm under the visible skin the depth map sees


def main(video, old_npz, out_npz):
    O = np.load(old_npz)
    K = np.median(O["K"], 0)
    cap = cv2.VideoCapture(video); fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(cv2.resize(bgr, (W, H), interpolation=cv2.INTER_AREA))
    rgbs = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames])
    t0 = time.time()
    cache = out_npz.replace(".npz", "_depth.npy")          # VDA_STREAM=1: online/streaming VDA (one frame at a time)
    if os.path.exists(cache):          # cached at half resolution (VDA itself runs at ~518 px)
        depths = np.load(cache)
    else:
        depths = vda_depth_stream(rgbs) if os.environ.get("VDA_STREAM") else vda_depth(rgbs, fps)
        depths = np.stack([cv2.resize(d, (W // 2, H // 2), interpolation=cv2.INTER_AREA) for d in depths])
        np.save(cache, depths.astype(np.float16))
    depths = np.stack([cv2.resize(d.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR) for d in depths])
    print(f"{os.path.basename(video)} VDA {len(depths)} frames in {time.time() - t0:.0f}s, "
          f"median depth {np.median(depths):.2f} m", flush=True)
    _rest(video, out_npz, frames, rgbs, depths, K, fps, t0)


def vda_depth(rgbs, fps):
    m = VideoDepthAnything(encoder="vitl", features=256, out_channels=[256, 512, 1024, 1024], metric=True)
    m.load_state_dict(torch.load("/work/models/vda_repo/checkpoints/metric_video_depth_anything_vitl.pth", map_location="cpu"), strict=True)
    m = m.cuda().eval()
    depths, _ = m.infer_video_depth(rgbs, fps, input_size=518, device="cuda")
    del m; torch.cuda.empty_cache()
    return np.asarray(depths, np.float32)


def vda_depth_stream(rgbs):
    """Online (streaming) VDA: each frame is inferred once, reusing the cached hidden states of the temporal
    attention from past frames (no future frames, constant memory) - the real-time variant of the same model."""
    from video_depth_anything.video_depth_stream import VideoDepthAnything as VDAStream
    m = VDAStream(encoder="vitl", features=256, out_channels=[256, 512, 1024, 1024])
    m.load_state_dict(torch.load("/work/models/vda_repo/checkpoints/metric_video_depth_anything_vitl.pth", map_location="cpu"), strict=True)
    m = m.cuda().eval()
    depths = [m.infer_video_depth_one(f, input_size=518, device="cuda") for f in rgbs]
    del m; torch.cuda.empty_cache()
    return np.asarray(depths, np.float32)


def _rest(video, out_npz, frames, rgbs, depths, K, fps, t0):

    lm = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path="/models/hand_landmarker.task"),
        running_mode=vision.RunningMode.VIDEO, num_hands=2,
        min_hand_detection_confidence=0.3, min_hand_presence_confidence=0.3, min_tracking_confidence=0.3))
    vy, vx = np.mgrid[0:H, 0:W]
    rays = np.stack([(vx - K[0, 2]) / K[0, 0], (vy - K[1, 2]) / K[1, 1], np.ones((H, W))], -1).astype(np.float32)
    gy, gx = np.mgrid[0:H:8, 0:W:8]
    rec = {k: [] for k in ["t", "K", "table", "wall", "saucer_px", "saucer_xyz", "saucer_fill", "hand_present",
                           "hand_score", "hand_uv", "hand_xyz", "hand_xyz_depth", "hand_R", "coarse"]}
    for fi, (bgr, rgb, D) in enumerate(zip(frames, rgbs, depths)):
        ts = fi / fps
        P = rays * D[..., None]; M = np.isfinite(D) & (D > 0.05) & (D < 5.0)
        res = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), int(ts * 1000))
        present = np.zeros(2, bool); score = np.zeros(2); uvs = np.full((2, 21, 2), np.nan)
        xyz = np.full((2, 21, 3), np.nan); xyz_d = np.full((2, 21, 3), np.nan); Rh = np.full((2, 3, 3), np.nan)
        hand_mask = np.zeros((H, W), np.uint8)
        for h, wl, hd in zip(res.hand_landmarks, res.hand_world_landmarks, res.handedness):
            k = 0 if hd[0].category_name == "Right" else 1
            if present[k] and hd[0].score <= score[k]:
                continue
            uv = np.array([[p.x * W, p.y * H] for p in h]); world = np.array([[p.x, p.y, p.z] for p in wl])
            d3 = np.array([sample_patch(P, M, u, v) for u, v in np.clip(uv, 0, [W - 1, H - 1])])
            ok, rv, tv = cv2.solvePnP(world.astype(np.float64), uv.astype(np.float64), K, None, flags=cv2.SOLVEPNP_SQPNP)
            if ok:
                ok, rv, tv = cv2.solvePnP(world.astype(np.float64), uv.astype(np.float64), K, None, rv, tv,
                                          useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
            ok_palm = [j for j in PALM if np.isfinite(d3[j]).all() and 0 <= uv[j, 0] < W and 0 <= uv[j, 1] < H]
            if ok and len(ok_palm) >= 3:
                R = cv2.Rodrigues(rv)[0]; X = world @ R.T + tv.ravel()
                # distance from VDA: scale the PnP hand about the camera centre (keeps every joint on its image ray,
                # so the reprojection and the orientation are unchanged) until its palm joints sit SKIN behind the
                # depth-map surface (robust median over the visible palm joints)
                s = float(np.median((d3[ok_palm, 2] + SKIN) / X[ok_palm, 2]))
                if X[:, 2].min() > 0 and 0.3 < s < 3.0:
                    xyz[k] = s * X; Rh[k] = R
            present[k], score[k], uvs[k], xyz_d[k] = True, hd[0].score, uv, d3
            cv2.fillConvexPoly(hand_mask, cv2.convexHull(uv.astype(np.int32)), 1)
        hand_mask = cv2.dilate(hand_mask, np.ones((41, 41), np.uint8))

        g = P[gy, gx]; gm = M[gy, gx] & (hand_mask[gy, gx] == 0)
        table, inl = ransac_plane(g[gm].reshape(-1, 3))
        if table is not None and table[3] < 0:
            table = -table
        wall = np.full(4, np.nan)
        if table is not None:
            h_above = g @ table[:3] + table[3]
            cand = gm & (h_above > 0.04) & (gy < H * 0.3)
            cp = g[cand]
            if len(cp) > 80:
                wpl, winl = ransac_plane(cp, thr=0.01)
                if wpl is not None and abs(wpl[:3] @ table[:3]) < 0.35 and winl.mean() > 0.5:
                    wall = wpl
        else:
            table = np.full(4, np.nan)
        sc = find_saucer(bgr); spx = np.full(5, np.nan); sxyz = np.full(3, np.nan); sfill = 0.0
        if sc is not None and np.isfinite(table).all():
            spx = np.array(sc[:5]); sfill = sc[5]
            ray = np.linalg.inv(K) @ np.array([sc[0], sc[1], 1.0])
            sxyz = -table[3] / (table[:3] @ ray) * ray
        for kk, vv in zip(rec, [ts, K, table, wall, spx, sxyz, sfill, present, score, uvs, xyz, xyz_d, Rh,
                                P[4::8, 4::8].astype(np.float16)]):
            rec[kk].append(vv)
    np.savez_compressed(out_npz, fps_src=fps, stride=1,
                        depth_src="Metric-Video-Depth-Anything-Large" + (" (streaming)" if os.environ.get("VDA_STREAM") else ""),
                        **{k: np.array(v) for k, v in rec.items()})
    print("saved", out_npz, len(rec["t"]), f"frames, total {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:4])
