"""Map table-frame human hand trajectories onto the Unitree G1 (Isaac Lab fixed-base upper-body env).

World frame of the Isaac Lab env: G1 pelvis at (0, 0, 0.75), yaw +90 deg -> robot faces +y, robot-left = -x.
Human table frame: x forward, y left, z up, origin = saucer centre.

Mapping (one similarity transform per episode, shared by hands AND objects so contacts stay consistent):
    p_world = S_robot + s * R_wt @ (p_table - S_human)
where S_* are the shoulder-centre points and s = G1 arm length / human arm length.
Hand *shape* (finger joints relative to the wrist) is not scaled - dex-retargeting has its own scaling.

Output <clip>_g1.npz:
  t                (N,)          50 Hz time
  joints_{right,left} (N,26,7)   OpenXR joints [x,y,z,qw,qx,qy,qz] in world
  valid_{right,left}  (N,)       tracking available
  blend_{right,left}  (N,)       0..1 weight vs. the robot's rest pose (smooth hand-in/hand-out)
  meta (json): scale, mug/saucer/table placement, grasp/release times
"""
import sys, json, argparse
import numpy as np
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation as Rot, Slerp

PELVIS_W = np.array([0.0, 0.0, 0.75])
R_WT = Rot.from_euler("z", 90, degrees=True).as_matrix()      # table/robot-local -> world
SHOULDER_CENTRE_W = PELVIS_W + R_WT @ np.array([-0.004, 0.0, 0.292])
G1_ARM = 0.378                                                 # shoulder -> wrist_yaw, straight (URDF)


def wrist_frame(J, right):
    """OpenXR wrist axes from 21 MediaPipe-order joints: +Y dorsal, +Z fingers->wrist, X = Y x Z."""
    w, imcp, mmcp, pmcp = J[0], J[5], J[9], J[17]
    z = w - mmcp; z /= np.linalg.norm(z)
    vi, vp = imcp - w, pmcp - w
    y = np.cross(vp, vi) if right else np.cross(vi, vp)
    y -= (y @ z) * z; y /= np.linalg.norm(y)
    x = np.cross(y, z)
    return np.stack([x, y, z], 1)


def _qslerp(q0, q1, w):
    if q0 @ q1 < 0:
        q1 = -q1
    th = np.arccos(np.clip(q0 @ q1, -1, 1))
    if th < 1e-6:
        return q0
    return (np.sin((1 - w) * th) * q0 + np.sin(w * th) * q1) / np.sin(th)


def cup_upright_tilt(Rts, t, g, r, ease=0.5, side=False):
    """The mug stays upright in the human's hand from grasp to release, and the hand holds it rigidly, so the hand's
    TILT (how its axes sit relative to the table's vertical) is constant over the carry; only its yaw about the
    vertical can change.  From a top-down head camera the yaw is the in-image rotation (well measured by MediaPipe)
    and the tilt is the out-of-plane part (poorly measured: it drifts 20-40 deg).  So: R = Rz(yaw_t) * S, with S the
    swing (tilt) part averaged over the carry, eased in over `ease` s before the grasp and out after release."""
    q = Rot.from_matrix(Rts).as_quat()                       # xyzw, table frame (z up)
    tw = np.stack([np.zeros(len(q)), np.zeros(len(q)), q[:, 2], q[:, 3]], 1)
    tw /= np.maximum(np.linalg.norm(tw, axis=1, keepdims=True), 1e-9)                     # twist about z
    sw = (Rot.from_quat(tw).inv() * Rot.from_quat(q)).as_quat()                           # swing: q = tw * sw
    c = (t >= g) & (t <= r)
    if c.sum() < 3:
        return Rts
    sc = sw[c] * np.sign(sw[c] @ sw[c][len(sw[c]) // 2])[:, None]
    S = sc.mean(0); S /= np.linalg.norm(S)                                                # mean tilt over the carry
    if side:
        # Side grip (palm vertical against the mug, thumb side up, fingers wrapping horizontally).  From the
        # top-down head camera the measured palm faces 54-68 deg downward in every clip (it sees the back of the
        # hand), while the hand actually holds the cup from the side.  Rotate the mean hand minimally so that its
        # pinky-side axis (OpenXR +X for the right hand) points straight down; the palm's heading toward the mug
        # and the per-frame yaw are kept.
        x0 = Rot.from_quat(S).apply([1.0, 0, 0]); down = np.array([0, 0, -1.0])
        ax = np.cross(x0, down); sn = np.linalg.norm(ax)
        if sn > 1e-6:
            S = (Rot.from_rotvec(ax / sn * np.arctan2(sn, x0 @ down)) * Rot.from_quat(S)).as_quat()
    qc = (Rot.from_quat(tw) * Rot.from_quat(S)).as_quat()
    ss = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))
    w = np.where(t <= r, ss((t - (g - ease)) / ease), 1 - ss((t - r) / ease))
    out = np.array([_qslerp(q[i], qc[i], w[i]) for i in range(len(q))])
    return Rot.from_quat(out / np.linalg.norm(out, axis=1, keepdims=True)).as_matrix()


def to_openxr26(J, Rw):
    """21 MediaPipe joints (world) + wrist rotation -> 26 OpenXR joints [pos, quat wxyz]."""
    q = Rot.from_matrix(Rw).as_quat()[[3, 0, 1, 2]]
    pts = [(J[0] + J[9]) / 2, J[0], J[1], J[2], J[3], J[4]]
    for mcp in (5, 9, 13, 17):
        pts += [J[0] + 0.25 * (J[mcp] - J[0]), J[mcp], J[mcp + 1], J[mcp + 2], J[mcp + 3]]
    return np.concatenate([np.array(pts), np.tile(q, (26, 1))], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("traj"); ap.add_argument("out")
    ap.add_argument("--human-arm", type=float, default=0.57)
    ap.add_argument("--cam-to-shoulder", type=float, nargs=3, default=[-0.08, 0.0, 0.0],
                    help="offset from mean camera position to the human shoulder centre (table frame)")
    ap.add_argument("--hz", type=float, default=50.0)
    ap.add_argument("--smooth", type=float, default=0.5, help="position smoothing window (s)")
    ap.add_argument("--correct", choices=["none", "world"], default="none",
                    help="human-side landing correction: none (default; the replay fits the landing on the robot's own grip) "
                         "or world (v2: shift the carry by -(palm_at_release + mug_offset))")
    ap.add_argument("--carry-tilt", choices=["side", "cup", "perceived"], default="side",
                    help="side: side grip (palm vertical, thumb up) while holding the mug, yaw tracked; "
                         "cup: measured tilt held constant over the carry; perceived: raw measured orientation")
    ap.add_argument("--smooth-rot", type=float, default=0.6, help="wrist-rotation smoothing window (s)")
    a = ap.parse_args()

    d = np.load(a.traj); t = d["t"]; H = d["hands"]; C = d["cam_pos"]; S = json.loads(str(d["summary"]))
    s = G1_ARM / a.human_arm
    S_h = C.mean(0) + np.array(a.cam_to_shoulder)
    M = lambda p: SHOULDER_CENTRE_W + s * (np.asarray(p) - S_h) @ R_WT.T     # table point(s) -> world

    tn = np.arange(0, t[-1], 1.0 / a.hz); N = len(tn)
    out = dict(t=tn)
    # Goal correction: perception drift (head moving while the saucer is hidden) can leave the carried mug
    # a few cm off the saucer. Warp the right hand smoothly between grasp and release so the mug lands on the
    # saucer centre, then fade the correction out over 1 s after release.
    warp = np.zeros((len(t), 3)); corr = None
    if a.correct == "world" and all(k in S for k in ("grasp_t", "release_t", "mug_offset", "palm_at_release")):
        corr = -(np.array(S["palm_at_release"][:2]) + np.array(S["mug_offset"]))   # saucer is at the origin
        g, r = S["grasp_t"], S["release_t"]
        ss = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))
        w = np.where(t <= r, ss((t - g) / max(r - g, 1e-3)), 1 - ss((t - r) / 1.0))
        warp[:, :2] = w[:, None] * corr
    for k, name in [(0, "right"), (1, "left")]:
        X = H[:, k] + (warp[:, None, :] if k == 0 else 0)            # (T,21,3) table frame
        ok = np.isfinite(X).all((1, 2))
        valid = np.zeros(N, bool); Xi = np.full((N, 21, 3), np.nan)
        if ok.sum() >= 2:
            idx = np.where(ok)[0]
            flat = X[ok].reshape(ok.sum(), -1)
            Xi = np.stack([np.interp(tn, t[ok], flat[:, j]) for j in range(flat.shape[1])], 1).reshape(N, 21, 3)
            # valid if the nearest original samples on both sides are valid and close in time
            nxt = np.searchsorted(t[idx], tn); prv = np.clip(nxt - 1, 0, len(idx) - 1); nxt = np.clip(nxt, 0, len(idx) - 1)
            valid = (tn >= t[idx[0]]) & (tn <= t[idx[-1]]) & ((t[idx][nxt] - t[idx][prv]) < 0.25)
            w = max(5, int(a.hz * a.smooth) | 1)
            if valid.sum() > w:
                Xi[valid] = savgol_filter(Xi[valid], w, 2, axis=0)
        J = np.zeros((N, 26, 7)); J[..., 3] = 1
        dorsal_z = []
        vi = np.where(valid)[0]
        Rts = np.array([wrist_frame(Xi[i], right=(k == 0)) for i in vi]) if len(vi) else np.zeros((0, 3, 3))
        if len(vi) > 5:
            # low-pass the wrist rotation: align quaternion signs, Savitzky-Golay per component, renormalise
            qs = Rot.from_matrix(Rts).as_quat()
            for j in range(1, len(qs)):
                if qs[j] @ qs[j - 1] < 0:
                    qs[j] = -qs[j]
            wq = min(len(qs) - (1 - len(qs) % 2), max(5, int(a.hz * a.smooth_rot) | 1))
            qs = savgol_filter(qs, wq, 2, axis=0); qs /= np.linalg.norm(qs, axis=1, keepdims=True)
            Rts = Rot.from_quat(qs).as_matrix()
        if k == 0 and len(vi) > 5 and a.carry_tilt in ("cup", "side") and all(e in S for e in ("grasp_t", "release_t")):
            Rts = cup_upright_tilt(Rts, tn[vi], S["grasp_t"], S["release_t"], side=(a.carry_tilt == "side"))
        if k == 0 and len(vi) > 5 and all(e in S for e in ("grasp_t", "mug_xy")):
            # the human's mug path (base centre), rigid in the smoothed wrist frame from the grasp on: the robot's
            # carried mug is fitted to follow it frame by frame
            PALM = [0, 5, 9, 13, 17]
            jg = int(np.argmin(np.abs(tn[vi] - S["grasp_t"]))); ig = vi[jg]
            pg = Xi[ig, PALM].mean(0)
            off_hb = Rts[jg].T @ (np.r_[S["mug_xy"], 0.0] - pg)
            mp = np.full((N, 3), np.nan)
            for i, Rt in zip(vi, Rts):
                mp[i] = Xi[i, PALM].mean(0) + Rt @ off_hb
            out["mug_path_w"] = M(mp)
        for i, Rt in zip(vi, Rts):
            Jt = Xi[i]; dorsal_z.append(Rt[2, 1])
            wrist_w = M(Jt[0]); Jw = wrist_w + (Jt - Jt[0]) @ R_WT.T      # hand shape unscaled
            J[i] = to_openxr26(Jw, R_WT @ Rt)
        # blend weight: ramps over 0.8 s at the edges of each valid run
        dist = np.full(N, np.inf); last = tn[0]          # the clip start counts as an edge: ease in from rest
        for i in range(N):
            last = tn[i] if not valid[i] else last; dist[i] = tn[i] - last
        last = np.inf
        for i in range(N - 1, -1, -1):
            last = tn[i] if not valid[i] else last; dist[i] = min(dist[i], last - tn[i])
        out[f"joints_{name}"] = J; out[f"valid_{name}"] = valid
        out[f"blend_{name}"] = np.where(valid, np.clip(dist / 0.8, 0, 1), 0.0)   # 0.8 s hand-in/hand-out ramps
        out[f"dorsal_up_frac_{name}"] = float(np.mean(np.array(dorsal_z) > 0)) if dorsal_z else 0.0

    # the human's head camera, mapped into the robot world (same similarity as the hands): lets the replay render
    # the robot from exactly the viewpoint of the source video
    if "cam_pos" in d.files and "cam_R" in d.files:
        C_R = d["cam_R"]; okc = np.isfinite(C).all(1) & np.isfinite(C_R).all((1, 2))
        if okc.sum() >= 2:
            tq = np.clip(tn, t[okc][0], t[okc][-1])
            cp = np.stack([np.interp(tq, t[okc], C[okc, j]) for j in range(3)], 1)
            cr = Slerp(t[okc], Rot.from_matrix(C_R[okc]))(tq)
            out["cam_pos_w"] = M(cp)
            out["cam_quat_w"] = Rot.from_matrix(np.einsum("ij,tjk->tik", R_WT, cr.as_matrix())).as_quat()[:, [3, 0, 1, 2]]  # OpenCV axes, wxyz

    meta = dict(clip=a.traj.split("/")[-1].replace("_traj.npz", ""), scale=s, human_shoulder_table=S_h.tolist(),
                saucer_w=M([0, 0, 0]).tolist(), table_top_z=float(M([0, 0, 0])[2]), source=S)
    if "mug_xy" in S:
        meta["mug_w"] = M([*S["mug_xy"], 0.0]).tolist()
        meta["mug_height_scaled"] = s * S.get("mug_h", 0.1)
    meta["release_correction_xy"] = None if corr is None else corr.tolist()
    if "palm_at_grasp" in S:      # human palm centre at the grasp, mapped to world (used to seat the mug in the robot hand)
        meta["palm_at_grasp_w"] = M(S["palm_at_grasp"]).tolist()
    for e in ("grasp_t", "release_t"):
        if e in S:
            meta[e] = S[e]
    meta["cam_fx_px"] = S.get("cam_fx_px", 785.6); meta["cam_width_px"] = S.get("cam_width_px", 1280)
    meta["dorsal_up_frac"] = {n: out.pop(f"dorsal_up_frac_{n}") for n in ("right", "left")}
    # suggested table: covers everything the hands/objects touch, near edge kept clear of the robot body
    pts = [meta["saucer_w"]] + ([meta["mug_w"]] if "mug_w" in meta else [])
    pts = np.array(pts)
    meta["table_hint"] = dict(top_z=meta["table_top_z"], x_range=[float(pts[:, 0].min() - 0.35), float(pts[:, 0].max() + 0.35)],
                              y_near=0.22, y_far=float(max(pts[:, 1].max() + 0.3, 0.7)))
    np.savez_compressed(a.out, meta=json.dumps(meta), **out)
    print(json.dumps({k: (np.round(v, 3).tolist() if isinstance(v, list) else v) for k, v in meta.items() if k != "source"}))


if __name__ == "__main__":
    main()
