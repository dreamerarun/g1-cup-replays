"""Turn per-frame camera-frame perception into smooth table-frame trajectories.

Table frame: origin = saucer centre on the table surface, +z up (table normal),
+x = forward (from the person toward the wall), +y = left.

Usage: python3 postprocess.py <perception.npz> <out.npz> [--saucer-diam 0.105]
"""
import sys, os, json, argparse
import numpy as np
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation as Rot, Slerp
from scipy.ndimage import median_filter

PALM = [0, 5, 9, 13, 17]


def interp_nan(t, x, max_gap=None):
    """Linear-interpolate NaN rows of x (T,...) over time; leave long gaps NaN if max_gap set."""
    x = x.copy(); shp = x.shape; x2 = x.reshape(len(t), -1)
    ok = np.isfinite(x2).all(1)
    if ok.sum() < 2:
        return x
    for j in range(x2.shape[1]):
        x2[~ok, j] = np.interp(t[~ok], t[ok], x2[ok, j])
    if max_gap is not None:                          # re-blank gaps longer than max_gap
        idx = np.where(ok)[0]
        for a, b in zip(idx[:-1], idx[1:]):
            if t[b] - t[a] > max_gap:
                x2[a + 1:b] = np.nan
        x2[:idx[0]] = np.nan if t[idx[0]] - t[0] > max_gap else x2[:idx[0]]
        x2[idx[-1] + 1:] = np.nan if t[-1] - t[idx[-1]] > max_gap else x2[idx[-1] + 1:]
    return x2.reshape(shp)


def smooth(x, win, poly=2):
    T = len(x)
    win = min(win, T - (1 - T % 2))
    if win < poly + 2:
        return x
    out = x.copy(); flat = out.reshape(T, -1)
    ok = np.isfinite(flat).all(1)
    # smooth each contiguous valid run separately
    i = 0
    while i < T:
        if not ok[i]:
            i += 1; continue
        j = i
        while j < T and ok[j]:
            j += 1
        n = j - i; w = min(win, n if n % 2 else n - 1)
        if w > poly + 1:
            flat[i:j] = savgol_filter(flat[i:j], w, poly, axis=0)
        i = j
    return out


def fix_handedness(t, pres, uv, xyz):
    """MediaPipe occasionally flips Right/Left for a frame. Re-assign slots (0=right, 1=left):
    two hands -> the one further right in the image is the right hand; one hand -> nearest recent track."""
    T = len(t); P = np.zeros_like(pres); U = np.full_like(uv, np.nan); X = np.full_like(xyz, np.nan)
    last = [None, None]; last_t = [-1e9, -1e9]
    for i in range(T):
        dets = [k for k in range(2) if pres[i, k] and np.isfinite(xyz[i, k]).all()]
        assign = {}
        if len(dets) == 2:
            a, b = dets
            r, l = (a, b) if uv[i, a, 0, 0] >= uv[i, b, 0, 0] else (b, a)
            assign = {0: r, 1: l}
        elif len(dets) == 1:
            k = dets[0]; w = xyz[i, k, 0]
            dist = [np.linalg.norm(w - last[j]) if last[j] is not None and t[i] - last_t[j] < 0.5 else np.inf for j in range(2)]
            if min(dist) < 0.12:
                j = int(np.argmin(dist))
            else:                                   # no track history: egocentric view -> image side decides
                u = uv[i, k, 0, 0] / 1280.0
                j = 1 if u < 0.35 else (0 if u > 0.65 else k)
            assign = {j: k}
        for j, k in assign.items():
            P[i, j], U[i, j], X[i, j] = True, uv[i, k], xyz[i, k]
            last[j], last_t[j] = xyz[i, k, 0], t[i]
    return P, U, X


def find_mug(t, coarse, sc, R_tc, p_c, uv, t_max=1.5, t_min=-1.0, excl=0.09):
    """Locate the mug in the first frames: a compact blob 3-15 cm above the table that does not touch the
    image border (the forearm does) and is not a hand. Returns (xy, height) in table frame or (None, None)."""
    import cv2
    gh, gw = coarse.shape[1:3]; xs, hs = [], []
    for i in np.where((t <= t_max) & (t >= t_min))[0]:
        P = coarse[i].astype(np.float64) * sc[i]
        Q = P.reshape(-1, 3) @ R_tc[i].T + p_c[i]; Q = Q.reshape(gh, gw, 3)
        z = np.nan_to_num(Q[..., 2], nan=-1)
        m = ((z > 0.025) & (z < 0.16) & (np.linalg.norm(np.nan_to_num(Q[..., :2], nan=9), axis=-1) > excl)).astype(np.uint8)
        for k in range(2):                                # knock out hands
            if np.isfinite(uv[i, k]).all():
                hull = cv2.convexHull((uv[i, k] / 8).astype(np.int32))
                cv2.fillConvexPoly(m, hull, 0)
        n, lab, st, cen = cv2.connectedComponentsWithStats(m, 8)
        best = None
        for c in range(1, n):
            x0, y0, w, h, a = st[c]
            if x0 == 0 or y0 == 0 or x0 + w >= gw or y0 + h >= gh or a < 25 or a > 1200:
                continue
            q = Q[lab == c]; ext = np.ptp(q[:, :2], axis=0)
            if ext.max() > 0.24:                           # mug ~8-10 cm (+handle, +oblique side wall)
                continue
            top = np.percentile(q[:, 2], 95); rim = q[q[:, 2] > 0.75 * top]   # rim ring -> centre = mug axis
            if best is None or a > best[0]:
                best = (a, np.median(rim[:, :2], 0), top)
        if best:
            xs.append(best[1]); hs.append(best[2])
    if len(xs) < 2:
        return None, None
    return np.median(xs, 0), float(np.median(hs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp"); ap.add_argument("out")
    ap.add_argument("--saucer-diam", type=float, default=None, help="real saucer diameter (m); default: median estimate")
    ap.add_argument("--diam-ref", type=float, default=None, help="dataset-wide median diameter estimate to normalise to")
    ap.add_argument("--vo", default=None, help="visual-odometry npz from vo.py (fills camera pose between anchors)")
    ap.add_argument("--cam", default=None, help="VGGT camera-tracking npz from cam_track.py (one consistent world frame)")
    a = ap.parse_args()
    d = np.load(a.inp)
    t = d["t"]; T = len(t); K = d["K"]; table = d["table"].copy(); wall = d["wall"]
    spx = d["saucer_px"]; sxyz = d["saucer_xyz"]; sfill = d["saucer_fill"]
    hpres, huv, hxyz = fix_handedness(t, d["hand_present"], d["hand_uv"], d["hand_xyz"])
    fps = 1.0 / np.median(np.diff(t))
    win = int(round(fps * 0.33)) | 1

    # ---------- 1. per-frame scale from saucer size ----------
    # apparent diameter = major ellipse axis (px) * depth / fx.  Occlusion by the hand/mug only ever
    # makes the red blob smaller, so trust frames close to the local (+-1 s) upper envelope.
    diam = np.nanmax(spx[:, 2:4], axis=1) * sxyz[:, 2] / K[:, 0, 0]
    # The saucer can stay hidden under the mug for seconds, so use ONE scale per clip from its unoccluded size
    # (90th percentile of apparent diameter); "good" frames = saucer essentially fully visible.
    cand = np.isfinite(diam) & (sfill > 0.6)
    if cand.sum() >= 3:
        diam_est = float(np.percentile(diam[cand], 90))
        good = cand & (diam >= 0.85 * diam_est)
        ref = a.saucer_diam or a.diam_ref or diam_est
        sc = np.full(T, ref / diam_est)
    else:
        diam_est = np.nan; sc = np.ones(T); good = np.zeros(T, bool)
    table[:, 3] *= sc; sxyz = sxyz * sc[:, None]; hxyz = hxyz * sc[:, None, None, None]

    # ---------- 2. table frame axes expressed in camera coords ----------
    n = table[:, :3]                                     # up (toward camera)
    fwd = np.full((T, 3), np.nan)
    wok = np.isfinite(wall).all(1) & np.isfinite(n).all(1)
    for i in np.where(wok)[0]:
        w = wall[i, :3] * (1 if wall[i, 3] > 0 else -1)  # wall normal pointing toward camera
        f = -(w - (w @ n[i]) * n[i]); f /= np.linalg.norm(f)
        fwd[i] = f
    if wok.sum() < 2:                                    # fallback: optical axis projected on table
        for i in range(T):
            z = np.array([0, 0, 1.0]); f = z - (z @ n[i]) * n[i]; fwd[i] = f / np.linalg.norm(f)
    fwd = interp_nan(t, fwd); fwd = smooth(fwd, win * 2 + 1)
    # origin: saucer centre (only trust well-visible frames)
    sok = np.isfinite(sxyz).all(1) & good
    org = np.where(sok[:, None], sxyz, np.nan)

    # camera pose in table frame at ANCHOR frames: table plane + saucer centre (+ wall direction when seen)
    def anchor_pose(i):
        z = n[i] / np.linalg.norm(n[i]); x = fwd[i] - (fwd[i] @ z) * z; x /= np.linalg.norm(x); y = np.cross(z, x)
        R_ct = np.stack([x, y, z], 1)                    # columns = table axes in camera coords
        return R_ct.T, -R_ct.T @ org[i]                  # camera->table rotation, camera position in table frame
    base = np.isfinite(n).all(1) & np.isfinite(fwd).all(1) & np.isfinite(org).all(1)
    anchors = base & wok if (base & wok).sum() >= 3 else base      # prefer frames that also see the wall
    if anchors.sum() < 2:
        raise SystemExit("not enough frames with table+saucer to define a table frame")
    R_tc = np.full((T, 3, 3), np.nan); p_c = np.full((T, 3), np.nan)
    for i in np.where(anchors)[0]:
        R_tc[i], p_c[i] = anchor_pose(i)
    # robust anchors: drop anchors whose camera position jumps >4 cm from the median of their neighbours
    ai = np.where(anchors)[0]
    if len(ai) >= 5:
        med = np.array([np.median(p_c[ai[max(0, k - 3):k + 4]], 0) for k in range(len(ai))])
        bad = np.linalg.norm(p_c[ai] - med, axis=1) > 0.04
        R_tc[ai[bad]] = np.nan; p_c[ai[bad]] = np.nan; anchors[ai[bad]] = False

    vo_path = a.vo or ""
    cam_info = {}; cf = np.ones(T)
    if a.cam and os.path.exists(a.cam):
        # ---- VGGT camera tracking: one consistent world frame for the whole clip ----
        V = np.load(a.cam); kidx = V["idx"]; ext = V["extrinsic"].astype(float)
        vd, vc = V["depth"], V["depth_conf"]
        coarse = d["coarse"]
        # (a) metric scale of the VGGT world: VGGT depth vs saucer-scaled MoGe depth, per keyframe
        r = np.full(len(kidx), np.nan)
        for k, i in enumerate(kidx):
            if i >= T:
                continue
            zm = coarse[i, ..., 2].astype(float) * sc[i]; zv = vd[k].astype(float)
            m = np.isfinite(zm) & (zm > 0.05) & (zv > 1e-4) & (vc[k] > np.percentile(vc[k], 30))
            if m.sum() > 200:
                r[k] = np.median(zm[m] / zv[m])
        s_v = float(np.nanmedian(r))
        # (b) camera->world poses at every frame (keyframes interpolated: slerp + linear)
        Rcw = ext[:, :, :3]; tcw = ext[:, :, 3]
        Rwc = np.transpose(Rcw, (0, 2, 1)); pwc = -np.einsum("kij,kj->ki", Rwc, tcw) * s_v
        tk = t[np.clip(kidx, 0, T - 1)]
        sl = Slerp(tk, Rot.from_matrix(Rwc))
        tq = np.clip(t, tk[0], tk[-1])
        Rwc_all = sl(tq).as_matrix(); pwc_all = np.stack([np.interp(tq, tk, pwc[:, j]) for j in range(3)], 1)
        # (c) per-frame MoGe scale wobble: VGGT depth is multi-view consistent, so rescale each frame's MoGe points
        # (hands, saucer) by (VGGT-metric depth / MoGe depth) of that frame's scene
        corr = r / s_v
        okc = np.isfinite(corr) & (corr > 0.7) & (corr < 1.4)
        cf = np.ones(T)
        if okc.sum() >= 3:
            cf = np.interp(t, tk[okc], smooth(corr[okc][:, None], 5)[:, 0] if okc.sum() > 6 else corr[okc])
        hxyz = hxyz / cf[:, None, None, None]; sxyz_c = sxyz / cf[:, None]

        # (d) table frame in the VGGT world, each cue averaged over EVERY frame that sees it:
        #     up = table-plane normal, forward = toward the wall, origin = saucer centre
        def mean_dir(v, tol_deg=10.0):
            v = v / np.linalg.norm(v, axis=1, keepdims=True); m = v.mean(0); m /= np.linalg.norm(m)
            keep = v @ m > np.cos(np.deg2rad(tol_deg))
            if keep.sum() >= 2:
                m = v[keep].mean(0); m /= np.linalg.norm(m)
            return m, keep
        nz = np.isfinite(n).all(1)
        zw, _ = mean_dir(np.einsum("tij,tj->ti", Rwc_all[nz], n[nz]))
        wf = []
        for i in np.where(wok)[0]:
            nn = n[i] / np.linalg.norm(n[i]); w = wall[i, :3] * (1 if wall[i, 3] > 0 else -1)
            f = -(w - (w @ nn) * nn); wf.append(Rwc_all[i] @ (f / np.linalg.norm(f)))
        xw = mean_dir(np.array(wf))[0] if len(wf) >= 2 else Rwc_all[:, :, 2].mean(0)
        xw = xw - (xw @ zw) * zw; xw /= np.linalg.norm(xw); yw = np.cross(zw, xw)
        Rwt = np.stack([xw, yw, zw], 1)                     # columns = table axes in world
        si = np.where(sok)[0]
        ow = np.einsum("tij,tj->ti", Rwc_all[si], sxyz_c[si]) + pwc_all[si]
        o = np.median(ow, 0); dev = np.linalg.norm(ow - o, axis=1)
        inl = dev < max(0.02, 2.5 * np.median(dev)); o = ow[inl].mean(0)
        resid = np.linalg.norm(ow - o, axis=1)
        R_tc = np.einsum("ij,tjk->tik", Rwt.T, Rwc_all); p_c = (pwc_all - o) @ Rwt
        cam_info = dict(cam_tracking="vggt", vggt_scale=s_v, vggt_keyframes=int(len(kidx)),
                        moge_scale_wobble_p90=float(np.nanpercentile(np.abs(corr - 1), 90)),
                        saucer_world_spread_median_cm=float(np.median(resid) * 100),
                        saucer_world_spread_p90_cm=float(np.percentile(resid, 90) * 100),
                        saucer_frames_used=int(inl.sum()), wall_frames=int(len(wf)))
        vo_used = False
    elif vo_path and os.path.exists(vo_path):
        # Fill between anchors with visual odometry (X_i = R X_{i-1} + t), integrated forward from the previous
        # anchor and backward from the next one, blended by time so VO drift cannot accumulate.
        V = np.load(vo_path); Rr, tr, vok = V["R_rel"], V["t_rel"] * sc[:, None], V["ok"]
        ai = np.where(anchors)[0]
        F_R, F_p, B_R, B_p = [np.full_like(R_tc, np.nan), np.full_like(p_c, np.nan)] * 2
        F_R, F_p = R_tc.copy(), p_c.copy()
        for i in range(ai[0] + 1, T):
            if anchors[i]:
                continue
            Rm = Rr[i] if vok[i] else np.eye(3); tm = tr[i] if vok[i] else np.zeros(3)
            F_R[i] = F_R[i - 1] @ Rm.T; F_p[i] = F_p[i - 1] - F_R[i - 1] @ Rm.T @ tm
        B_R, B_p = R_tc.copy(), p_c.copy()
        for i in range(ai[-1] - 1, -1, -1):
            if anchors[i]:
                continue
            Rm = Rr[i + 1] if vok[i + 1] else np.eye(3); tm = tr[i + 1] if vok[i + 1] else np.zeros(3)
            B_R[i] = B_R[i + 1] @ Rm; B_p[i] = B_R[i + 1] @ tm + B_p[i + 1]
        for i in range(T):
            if anchors[i]:
                continue
            prv = ai[ai < i]; nxt = ai[ai > i]
            if len(prv) and len(nxt):
                w = (t[i] - t[prv[-1]]) / (t[nxt[0]] - t[prv[-1]])
                p_c[i] = (1 - w) * F_p[i] + w * B_p[i]
                R_tc[i] = Slerp([0, 1], Rot.from_matrix([F_R[i], B_R[i]]))([w]).as_matrix()[0]
            elif len(prv):
                R_tc[i], p_c[i] = F_R[i], F_p[i]
            else:
                R_tc[i], p_c[i] = B_R[i], B_p[i]
        rv = Rot.from_matrix(R_tc).as_rotvec()
        p_c = smooth(p_c, win * 2 + 1); rv = smooth(np.unwrap(rv, axis=0), win * 2 + 1)
        R_tc = Rot.from_rotvec(rv).as_matrix()
        vo_used = True
    else:
        ok = np.isfinite(p_c).all(1)
        p_c = smooth(interp_nan(t, p_c), win * 2 + 1)
        q = Rot.from_matrix(R_tc[ok]).as_quat()
        sl = Slerp(t[ok], Rot.from_quat(q))
        tq = np.clip(t, t[ok][0], t[ok][-1])
        rv = sl(tq).as_rotvec(); rv = smooth(rv, win * 2 + 1)
        R_tc = Rot.from_rotvec(rv).as_matrix()
        vo_used = False

    # ---------- 3. hands into table frame ----------
    H = np.full_like(hxyz, np.nan)
    for i in range(T):
        for k in range(2):
            if hpres[i, k] and np.isfinite(hxyz[i, k]).all():
                H[i, k] = hxyz[i, k] @ R_tc[i].T + p_c[i]
    # outlier rejection on wrist speed (> 3 m/s is implausible here)
    for k in range(2):
        w = H[:, k, 0]
        for _ in range(2):
            v = np.linalg.norm(np.diff(w, axis=0), axis=1) * fps
            bad = np.r_[False, v > 3.0] & np.r_[v > 3.0, False]   # spikes: fast in and out
            H[bad, k] = np.nan; w = H[:, k, 0]
        H[:, k] = interp_nan(t, H[:, k], max_gap=0.5)
        H[:, k] = smooth(H[:, k], win)
    saucer_t = np.zeros(3)                               # by definition

    # ---------- 4. mug location + grasp / release events for the right hand ----------
    mug_xy, mug_h = find_mug(t, d["coarse"], sc / cf, R_tc, p_c, huv)
    R = H[:, 0]; palm = np.nanmean(R[:, PALM], axis=1)
    grip = np.linalg.norm(R[:, 8] - R[:, 4], axis=1)     # thumb-index tip distance
    dist_s = np.linalg.norm(palm[:, :2] - saucer_t[:2], axis=1)
    speed = np.r_[0, np.linalg.norm(np.diff(palm, axis=0), axis=1) * fps]
    speed = np.where(np.isfinite(speed), speed, 9.0)
    valid = np.isfinite(dist_s)
    events = {}
    if mug_xy is not None:
        events.update(mug_xy=np.asarray(mug_xy).tolist(), mug_h=mug_h)
        MUG_R = 0.045
        # fingertip-to-rim distance: the palm centre stays ~11 cm from the mug axis in a side grasp
        tips = R[:, [4, 8, 12, 16, 20], :2]
        tip_d = np.nanmin(np.linalg.norm(tips - mug_xy, axis=-1), axis=1) - MUG_R
        tip_d = np.where(np.isfinite(tip_d), tip_d, 9.0)
        gap = max(2, int(fps * 0.3))
        first_run = lambda idx: idx[:np.argmax(np.r_[np.diff(idx) > gap, True]) + 1]
        near_m = np.where(valid & (tip_d < 0.06))[0]
        if len(near_m):
            # visits to the mug (split at gaps); the real grasp is the visit with the closest fingertip contact
            runs = np.split(near_m, np.where(np.diff(near_m) > gap)[0] + 1)
            run = min(runs, key=lambda r: tip_d[r].min())
            # people often hover before closing the hand: take the closest approach in the last second of the
            # visit, i.e. just before the hand (now carrying the mug) leaves the mug's start position
            tail = run[t[run] >= t[run[-1]] - 1.0]
            i_gr = tail[np.argmin(tip_d[tail] + 0.2 * speed[tail])]
            off = np.asarray(mug_xy) - palm[i_gr, :2]           # mug rides with the palm after the grasp
            # the mug is rigid in the HAND frame (the wrist turns ~10-40 deg while carrying): predict the carried
            # mug centre from each frame's wrist frame
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            from make_robot_traj import wrist_frame
            mc = np.r_[mug_xy, mug_h / 2]
            off_h = wrist_frame(R[i_gr], True).T @ (mc - palm[i_gr])
            mug_p = np.full((T, 3), np.nan)
            for i in range(T):
                if np.isfinite(R[i]).all() and np.isfinite(palm[i]).all():
                    mug_p[i] = palm[i] + wrist_frame(R[i], True) @ off_h
            mug_d = np.linalg.norm(mug_p[:, :2] - saucer_t[:2], axis=1)
            valid = valid & np.isfinite(mug_d)
            # release: after the carry has started, the moment the carried mug is closest to the saucer while the
            # hand is slow.  No hard distance gate - head motion while the saucer is hidden can drift the table
            # frame by 10-20 cm; the robot trajectory warp removes it and large drifts are flagged.
            after = np.where(valid & (t > t[i_gr] + 0.3))[0]
            if len(after):
                # set-down = lowest palm point within 2 s of first arriving over the saucer
                close = after[mug_d[after] <= np.nanmin(mug_d[after]) + 0.05]
                win2 = close[t[close] <= t[close[0]] + 2.0]
                i_rel = win2[np.argmin(palm[win2, 2] + 0.05 * speed[win2])]
                events.update(grasp_t=float(t[i_gr]), release_t=float(t[i_rel]),
                              palm_at_grasp=palm[i_gr].tolist(), palm_at_release=palm[i_rel].tolist(), mug_offset=off.tolist(),
                              mug_in_hand=off_h.tolist(), mug_at_release=mug_p[i_rel].tolist(),
                              mug_on_saucer_err=float(mug_d[i_rel]),
                              mug_on_saucer_err_world_offset=float(np.linalg.norm(palm[i_rel, :2] + off)),
                              large_drift=bool(mug_d[i_rel] > 0.12))

    # drift check: where the mug rests at the END of the clip (it should sit on the saucer = table origin; the
    # saucer is hidden under it then, so this measures the table frame exactly where anchors are missing)
    mug_end, _ = find_mug(t, d["coarse"], sc / cf, R_tc, p_c, huv, t_max=t[-1] + 1, t_min=t[-1] - 1.0, excl=0.0)
    if mug_end is not None:
        events.update(mug_end_xy=np.asarray(mug_end).tolist(), mug_end_err=float(np.linalg.norm(mug_end)))
    cam_h = p_c[:, 2]
    summary = dict(frames=T, fps=round(float(fps), 2), cam_fx_px=float(np.median(K[:, 0, 0])), cam_width_px=1280, scale_median=float(np.median(sc)),
                   saucer_diam_est=float(diam_est) if np.isfinite(diam_est) else None,
                   cam_height_mean=float(np.mean(cam_h)), cam_xy_mean=p_c[:, :2].mean(0).round(3).tolist(),
                   wall_frac=float(wok.mean()), saucer_frac=float(sok.mean()), anchor_frac=float(anchors.mean()), vo_used=vo_used, **cam_info,
                   right_valid=float(np.isfinite(H[:, 0, 0]).all(1).mean()),
                   left_valid=float(np.isfinite(H[:, 1, 0]).all(1).mean()), **events)
    np.savez_compressed(a.out, t=t, hands=H, cam_pos=p_c, cam_R=R_tc, scale=sc, grip=grip, summary=json.dumps(summary))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
