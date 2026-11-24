"""Replay video-derived hand motion on the Unitree G1 in Isaac Sim 5.1 / Isaac Lab 2.3.

Scene: Isaac Lab fixed-base G1 upper-body IK env (Pink IK + Dex3 tri-finger hands) with NVIDIA SimReady props
(oaktablesmall table, plate_small saucer recoloured red, Isaac SM_Mug_B1 mug recoloured white).

Per 50 Hz step: OpenXR-style hand joints -> Isaac Lab G1TriHandUpperBodyRetargeter (dex-retargeting for fingers,
wrist pose for IK) -> env.step().  Hands that are out of view blend smoothly to the robot's rest pose.

--grasp attach  : mug is scripted (kinematic): static, then rides with the right palm between grasp and
                  release, then is set down where the hand released it.  Robust kinematic replay.
--grasp physics : mug is a dynamic rigid body; success depends on the Dex3 fingers actually holding it.

Run (from ~/IsaacLab):
  ./isaaclab.sh -p /mnt/ntfsdata/vda_humanoid/scripts/replay_g1.py --episodes IMG_0832 --record --headless
"""
import argparse, glob, json, os, time
import pinocchio  # noqa: F401  -- must be imported before the Kit app starts (Pink IK / Isaac Sim type clash)
from isaaclab.app import AppLauncher

ap = argparse.ArgumentParser()
ap.add_argument("--traj_dir", default="/mnt/ntfsdata/vda_humanoid/g1_traj")
ap.add_argument("--out_dir", default="/mnt/ntfsdata/vda_humanoid/replays")
ap.add_argument("--episodes", nargs="*", default=None, help="clip names, e.g. IMG_0832 (default: all)")
ap.add_argument("--grasp", choices=["attach", "physics"], default="attach")
ap.add_argument("--record", action="store_true", help="write an mp4 per episode (enables cameras)")
ap.add_argument("--table_z", type=float, default=0.74, help="table-top height used for all episodes")
ap.add_argument("--ws_shift", type=float, nargs=2, default=None,
                help="(x, y) world shift of the whole workspace (hands + objects); default: automatic per episode "
                     "(mug-saucer midpoint to x=0.06, +12 cm forward but objects no further than y=0.36)")
ap.add_argument("--res", type=int, nargs=2, default=[960, 540])
ap.add_argument("--ws_y_max", type=float, default=0.32, help="auto workspace: furthest object distance in front of the pelvis (m)")
ap.add_argument("--orient_cost", type=float, default=0.5,
                help="IK wrist-orientation weight (Isaac Lab default 2.0; position weight is 8.0). Lower = favour hand position")
ap.add_argument("--waist", choices=["pitch", "full", "locked"], default="pitch",
                help="waist joints the IK may use: pitch = lean forward/back only (default), full = yaw/pitch/roll")
ap.add_argument("--left", choices=["rest", "follow"], default="rest",
                help="rest = keep the left arm at a natural rest pose; follow = copy the (idle) human left hand")
ap.add_argument("--grip", choices=["wrap", "retarget"], default="wrap",
                help="wrap = close the Dex3 fingers onto the mug (contact search on the collision meshes) while carrying; "
                     "retarget = finger joints straight from dex-retargeting")
ap.add_argument("--debug_marker", action="store_true", help="draw a green sphere at the mug's simulated position")
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
if args.record:
    args.enable_cameras = True
app = AppLauncher(args).app

import numpy as np, torch
import isaaclab.sim as sim_utils
import isaaclab.utils.math as mu
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.sim.spawners.from_files.from_files_cfg import UsdFileCfg
from isaaclab.devices.device_base import DeviceBase
from isaaclab.devices.openxr.common import HAND_JOINT_NAMES
from isaaclab.devices.openxr.retargeters.humanoid.unitree.trihand.g1_upper_body_retargeter import (
    G1TriHandUpperBodyRetargeter, G1TriHandUpperBodyRetargeterCfg)
from isaaclab_tasks.manager_based.locomanipulation.pick_place.fixed_base_upper_body_ik_g1_env_cfg import (
    FixedBaseUpperBodyIKG1EnvCfg)

ASSETS = "/mnt/ntfsdata/vda_humanoid/assets"
TABLE_POS = (0.05, 0.59)   # table centre (x, y): 1.2 m across the robot, 0.9 m deep -> near edge at y = 0.14
TABLE_NEAR = TABLE_POS[1] - 0.45

# ---------------- scene ----------------
cfg = FixedBaseUpperBodyIKG1EnvCfg()
cfg.scene.num_envs = 1
cfg.scene.packing_table = AssetBaseCfg(
    prim_path="/World/envs/env_.*/Table",
    init_state=AssetBaseCfg.InitialStateCfg(pos=(*TABLE_POS, 0.0)),
    spawn=UsdFileCfg(usd_path=f"{ASSETS}/table.usda", scale=(1.0, 1.0, args.table_z / 1.01)))
kin = args.grasp == "attach"
cfg.scene.object = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/Object",
    init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.45, args.table_z + 0.002)),
    # attach mode: a dynamic body with gravity off, teleported every step (kinematic bodies teleported each step
    # were not refreshed in the rendered image); physics mode: a normal dynamic mug.
    spawn=UsdFileCfg(usd_path=f"{ASSETS}/mug.usda",
                     # sleep_threshold=0: a teleported, gravity-free body would otherwise fall asleep and PhysX
                     # stops pushing its pose to the renderer (it froze at the spawn pose)
                     rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=kin, sleep_threshold=0.0,
                                                                  stabilization_threshold=0.0),
                     # attach mode scripts the mug, so it must not shove the fingers (an immovable kinematic body would)
                     collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=not kin)))
cfg.scene.saucer = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/Saucer",
    init_state=RigidObjectCfg.InitialStateCfg(pos=(0.15, 0.45, args.table_z + 0.001)),
    spawn=UsdFileCfg(usd_path=f"{ASSETS}/saucer.usda",
                     rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True)))
if args.record:
    from isaaclab.sensors import CameraCfg
    # robot point-of-view camera (like the neck-mounted phone in the source clips): on the torso, pitched down ~55 deg
    cfg.scene.ego_cam = CameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/torso_link/ego_cam", update_period=0.0, height=360, width=640, data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=12.0, horizontal_aperture=20.955, clipping_range=(0.05, 10.0)),
        offset=CameraCfg.OffsetCfg(pos=(0.12, 0.0, 0.42), rot=(0.887, 0.0, 0.462, 0.0), convention="world"))
    # the source video's own viewpoint: the human head camera (tracked by VGGT) mapped into the robot world; moved
    # every step.  Same field of view as the phone (fx ~786 px at 1280 px -> 78 deg).
    cfg.scene.match_cam = CameraCfg(
        prim_path="{ENV_REGEX_NS}/match_cam", update_period=0.0, height=360, width=640, data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=785.6 / 1280 * 20.955, horizontal_aperture=20.955, clipping_range=(0.18, 10.0)))   # near clip hides the robot's own chest/head (the camera sits where the human's chest is)
# Torso: the human barely moves the torso in this task; letting IK use waist yaw/roll made the G1 twist and roll
# by 20-50 deg. Uncontrolled joints are held at their default (0).
ik = cfg.actions.upper_body_ik
if args.waist != "full":
    ik.pink_controlled_joint_names = [n for n in ik.pink_controlled_joint_names if not n.startswith("waist")]
    if args.waist == "pitch":
        ik.pink_controlled_joint_names.append("waist_pitch_joint")
    for task in ik.controller.variable_input_tasks:
        if hasattr(task, "controlled_joints") and task.controlled_joints:
            task.controlled_joints = [j for j in task.controlled_joints
                                      if not j.startswith("waist") or (args.waist == "pitch" and j == "waist_pitch_joint")]
if args.orient_cost is not None:
    for task in ik.controller.variable_input_tasks:
        if hasattr(task, "set_orientation_cost") and "wrist" in str(getattr(task, "frame", "")):
            task.set_orientation_cost(args.orient_cost)
cfg.terminations.object_dropping = None
cfg.terminations.success = None
cfg.episode_length_s = 120.0
cfg.viewer.eye = (0.35, 1.3, 1.1)      # across the table, facing the robot
cfg.viewer.lookat = (0.06, 0.3, 0.8)
cfg.viewer.resolution = tuple(args.res)

env = ManagerBasedRLEnv(cfg=cfg, render_mode="rgb_array" if args.record else None)
dev = env.device
hand_names = cfg.actions.upper_body_ik.hand_joint_names
ret = G1TriHandUpperBodyRetargeter(G1TriHandUpperBodyRetargeterCfg(
    sim_device=dev, hand_joint_names=hand_names, enable_visualization=False, num_open_xr_hand_joints=52))
robot, mug, saucer = env.scene["robot"], env.scene["object"], env.scene["saucer"]
bid = {n: robot.body_names.index(n) for n in ("left_wrist_yaw_link", "right_wrist_yaw_link")}
palm_name = next((n for n in robot.body_names if "right" in n and "palm" in n), "right_wrist_yaw_link")
bid["palm"] = robot.body_names.index(palm_name)
FINGER_J = {"thumb": ["right_hand_thumb_1_joint", "right_hand_thumb_2_joint"],
            "index": ["right_hand_index_0_joint", "right_hand_index_1_joint"],
            "middle": ["right_hand_middle_0_joint", "right_hand_middle_1_joint"]}
FINGER_L = {f: [j.replace("_joint", "_link") for j in js] for f, js in FINGER_J.items()}
# closing direction of each flexion joint (Dex3 right hand: index/middle close +, thumb closes -)
OPEN = {j: (0.5 if j == "right_hand_thumb_1_joint" else 0.0) for js in FINGER_J.values() for j in js}   # thumb swung clear
CLOSED = {j: float(robot.data.joint_pos_limits[0, robot.joint_names.index(j), 0 if "thumb" in j else 1]) for js in FINGER_J.values() for j in js}


def _hand_points(per_body=1200, kind="visual"):
    """Mesh vertices of the right hand's rigid bodies, in each body's own frame.  kind="visual": the render meshes
    (what the camera sees; contact is judged on these), "collision": the PhysX meshes."""
    import omni.usd
    from pxr import Usd, UsdGeom, UsdPhysics
    st = omni.usd.get_context().get_stage(); cache = UsdGeom.XformCache()
    want = [n for n in robot.body_names if n.startswith("right_hand_")] + ["right_wrist_yaw_link"]
    gm = lambda m: np.array([[m[i][j] for j in range(4)] for i in range(4)])
    out, rng = {}, np.random.default_rng(0)
    for p in Usd.PrimRange(st.GetPrimAtPath("/World/envs/env_0/Robot")):
        if p.GetName() in want and p.GetName() not in out and p.HasAPI(UsdPhysics.RigidBodyAPI):
            inv = np.linalg.inv(gm(cache.GetLocalToWorldTransform(p))); acc = []
            for q in Usd.PrimRange(p, Usd.TraverseInstanceProxies()):
                if q.IsA(UsdGeom.Mesh) and (("collision" in str(q.GetPath())) == (kind == "collision")):
                    v = np.array(UsdGeom.Mesh(q).GetPointsAttr().Get() or [], float)
                    if len(v):
                        acc.append((np.c_[v, np.ones(len(v))] @ gm(cache.GetLocalToWorldTransform(q)) @ inv)[:, :3])
            if acc:
                v = np.concatenate(acc); out[p.GetName()] = v[rng.choice(len(v), min(per_body, len(v)), replace=False)]
    return out


HPTS = _hand_points()
print("[replay] hand visual-mesh points:", {k: len(v) for k, v in HPTS.items()}, flush=True)


def _mug_dims():
    """Body radius and height of the spawned mug (bbox at spawn: handle along one horizontal axis)."""
    import omni.usd
    from pxr import Usd, UsdGeom
    st = omni.usd.get_context().get_stage()
    bb = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"]).ComputeWorldBound(
        st.GetPrimAtPath("/World/envs/env_0/Object")).ComputeAlignedRange()
    e = [float(bb.GetMax()[i] - bb.GetMin()[i]) for i in range(3)]
    spawn_z = args.table_z + 0.002 + float(env.scene.env_origins[0, 2])
    return 0.5 * min(e[0], e[1]), e[2], spawn_z - float(bb.GetMin()[2])


MUG_R, MUG_H, MUG_Z0 = _mug_dims()          # MUG_Z0: height of the mug's origin above its base
SAUCER_H = 0.021 * 0.5                      # plate_small is 2.1 cm tall, spawned with z-scale 0.5 (build_assets.py)
print("[replay] mug body radius %.3f m, height %.3f m, base offset %.3f m" % (MUG_R, MUG_H, MUG_Z0), flush=True)


def _mug_shape():
    """Mug render-mesh vertices in the mug frame (origin at the base centre, z up): body radius profile r(z) in 2 mm
    bins (handle sector excluded) and the handle's vertices."""
    import omni.usd
    from pxr import Usd, UsdGeom
    st = omni.usd.get_context().get_stage(); cache = UsdGeom.XformCache()
    gm = lambda m: np.array([[m[i][j] for j in range(4)] for i in range(4)])
    root = st.GetPrimAtPath("/World/envs/env_0/Object"); inv = np.linalg.inv(gm(cache.GetLocalToWorldTransform(root)))
    acc = []
    for q in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if q.IsA(UsdGeom.Mesh) and "collision" not in str(q.GetPath()) and "Tagging" not in str(q.GetPath()):
            v = np.array(UsdGeom.Mesh(q).GetPointsAttr().Get() or [], float)
            if len(v):
                acc.append((np.c_[v, np.ones(len(v))] @ gm(cache.GetLocalToWorldTransform(q)) @ inv)[:, :3])
    V = np.concatenate(acc); zmin = float(V[:, 2].min()); V[:, 2] -= zmin
    rim = V[V[:, 2] > 0.97 * V[:, 2].max()]                       # the rim is a circle (the handle joins lower)
    ctr = 0.5 * (rim[:, :2].min(0) + rim[:, :2].max(0))
    rho = np.linalg.norm(V[:, :2] - ctr, axis=1); far = V[rho > np.percentile(rho, 99)]
    hdir = (far[:, :2] - ctr).mean(0); hdir /= np.linalg.norm(hdir)
    ang = np.degrees(np.arccos(np.clip(((V[:, :2] - ctr) @ hdir) / np.maximum(rho, 1e-9), -1, 1)))
    Ht = float(V[:, 2].max()); zb = np.arange(0, Ht + 0.002, 0.002)
    body = ang > 50
    r = np.array([np.max(rho[body & (np.abs(V[:, 2] - z) < 0.002)], initial=0.0) for z in zb])
    r = np.where(r > 0, r, np.nan)
    ok = np.isfinite(r); r = np.interp(zb, zb[ok], r[ok])
    hr = np.interp(V[:, 2], zb, r)
    handle = V[(~body) & (rho > hr + 0.004)]
    rng = np.random.default_rng(0)
    handle = handle[rng.choice(len(handle), min(500, len(handle)), replace=False)] if len(handle) else np.zeros((0, 3))
    return dict(off=np.r_[ctr, zmin], zb=zb, r=r, H=Ht, handle=handle - np.r_[ctr, 0])


MSH = _mug_shape()
print("[replay] mug mesh: height %.3f m, radius base/mid/rim %.3f/%.3f/%.3f m, handle pts %d, axis offset %s" % (
    MSH["H"], MSH["r"][1], MSH["r"][len(MSH["r"]) // 2], MSH["r"][-1], len(MSH["handle"]), MSH["off"].round(4)), flush=True)
TOP_EXT = 0.012          # the cup counts as solid this far above its rim: nothing may dip into the opening


def mug_sd(P, mug_pose):
    """Signed distance of world points to the mug (body of revolution with a closed top extended TOP_EXT, plus the
    handle); negative = inside.  mug_pose: (x, y, z, qw, qx, qy, qz) of the mug root (= base centre)."""
    R = mu.matrix_from_quat(torch.tensor([mug_pose[3:7]], dtype=torch.float32))[0].numpy()
    L = (np.asarray(P) - np.asarray(mug_pose[:3])) @ R - MSH["off"]      # mug frame: base centre at the origin
    rho = np.linalg.norm(L[:, :2], axis=1); z = L[:, 2]; top = MSH["H"] + TOP_EXT
    side = rho - np.interp(np.clip(z, 0, MSH["H"]), MSH["zb"], MSH["r"])
    out_top, out_bot = z - top, -z
    d = np.where((z >= 0) & (z <= top), side, np.hypot(np.maximum(side, 0), np.maximum(out_top, out_bot)))
    d = np.where((z >= 0) & (z <= top) & (side < 0), np.maximum(side, np.maximum(out_top, out_bot)), d)
    if len(MSH["handle"]):
        dh = np.min(np.linalg.norm(L[:, None, :] - MSH["handle"][None], axis=2), axis=1) - 0.0015
        d = np.minimum(d, dh)
    return d


def hand_pts():
    """Right-hand collision points in the env frame, from the CURRENT PhysX link transforms."""
    Tl = robot.root_physx_view.get_link_transforms()[0].cpu().numpy()   # xyz + quat xyzw
    out = {}
    for b, P in HPTS.items():
        x = Tl[robot.body_names.index(b)]
        R = mu.matrix_from_quat(torch.tensor([[x[6], x[3], x[4], x[5]]], dtype=torch.float32))[0].numpy()
        out[b] = P @ R.T + x[:3] - ORIGIN
    return out


def mug_gap(P, mxy, z0, z1):
    """Distance of points to the mug's side wall (negative = inside), only points within the mug's height band."""
    band = (P[:, 2] > z0) & (P[:, 2] < z1)
    return float(np.min(np.linalg.norm(P[band, :2] - mxy, axis=1)) - MUG_R) if band.any() else np.inf


def set_hand_joints(qmap):
    ids = [robot.joint_names.index(n) for n in qmap]
    pos = robot.data.joint_pos[:, ids].clone(); pos[0] = torch.tensor(list(qmap.values()), dtype=pos.dtype, device=dev)
    robot.write_joint_state_to_sim(pos, torch.zeros_like(pos), joint_ids=ids)
    env.sim.forward()


def link_T(name):
    """Current PhysX pose of a robot link (env frame): position, rotation matrix."""
    x = robot.root_physx_view.get_link_transforms()[0].cpu().numpy()[robot.body_names.index(name)]
    R = mu.matrix_from_quat(torch.tensor([[x[6], x[3], x[4], x[5]]], dtype=torch.float32))[0].numpy()
    return x[:3] - ORIGIN, R


def _closure(mug_pose, shift, z_table, stop=0.0025):
    """Close thumb / index / middle (bisection, each separately) until each is `stop` from the mug surface
    (2.5 mm: the carried mug tracks the palm to ~1 mm, so a visible gap of 1-3 mm remains and nothing dips in).
    Returns closure fraction, touched flags, per-finger gap and the closed-hand points (shifted)."""
    lo = {f: 0.0 for f in FINGER_J}; hi = {f: 1.0 for f in FINGER_J}; touched = {f: False for f in FINGER_J}
    for _ in range(8):
        mid = {f: 0.5 * (lo[f] + hi[f]) for f in FINGER_J}
        set_hand_joints({j: OPEN[j] + mid[f] * (CLOSED[j] - OPEN[j]) for f, js in FINGER_J.items() for j in js})
        H = hand_pts()
        for f in FINGER_J:
            if mug_sd(np.concatenate([H[l] for l in FINGER_L[f] if l in H]) + shift, mug_pose).min() < stop:
                hi[f] = mid[f]; touched[f] = True
            else:
                lo[f] = mid[f]
    alpha = {f: (lo[f] if touched[f] else 0.6) for f in FINGER_J}
    q = {j: OPEN[j] + alpha[f] * (CLOSED[j] - OPEN[j]) for f, js in FINGER_J.items() for j in js}
    set_hand_joints(q)
    H = {k: v + shift for k, v in hand_pts().items()}
    gaps = {f: float(mug_sd(np.concatenate([H[l] for l in FINGER_L[f] if l in H]), mug_pose).min()) for f in FINGER_J}
    return alpha, touched, gaps, q, H


def fit_grasp(mug_pose, z_table):
    """Seat the mug in the robot hand at the grasp instant WITHOUT changing the hand's orientation (it is the
    human's): only the hand position is shifted (blended in over the reach).  Contact is judged on the render
    meshes of hand and mug (what the camera sees), with the cup closed over its opening.
    1) grid search over hand positions (in the hand frame around the grip pocket) with the hand open: no point
       inside the mug, palm/wrist above the table, palm surface ~3 mm from the mug;
    2) for the best candidates, close each finger until it is 2.5 mm from the mug; keep the closed hand above the
       table; score = palm gap + finger gaps (+ untouched fingers) + size of the shift.
    Returns (shift xyz, finger joint targets, info)."""
    keep = {n: float(robot.data.joint_pos[0, robot.joint_names.index(n)]) for js in FINGER_J.values() for n in js}
    th0 = {"right_hand_thumb_0_joint": float(robot.data.joint_pos[0, robot.joint_names.index("right_hand_thumb_0_joint")])}
    mxy = np.asarray(mug_pose[:2])
    set_hand_joints(dict(OPEN))
    pw, Rw = link_T("right_wrist_yaw_link"); f, nrm = Rw[:, 0], Rw[:, 1]; lat = np.cross(f, nrm)
    H = hand_pts()
    palm = np.concatenate([H[k] for k in ("right_hand_palm_link", "right_wrist_yaw_link") if k in H])
    s_palm = float(np.percentile((palm - pw) @ nrm, 98))
    x_th = float((link_T("right_hand_thumb_0_link")[0] - pw) @ f)
    R0 = float(np.median(MSH["r"]))
    pocket = pw + f * (x_th + R0 + 0.012) + nrm * (s_palm + R0)
    mc = np.r_[mxy, z_table + 0.5 * MSH["H"]]                    # mug centre
    base = mc - pocket                                            # shift that puts the pocket on the mug centre
    rng = np.random.default_rng(0)
    Pall = np.concatenate(list(H.values())); Pall = Pall[rng.choice(len(Pall), min(2500, len(Pall)), replace=False)]
    Pp = palm[rng.choice(len(palm), min(800, len(palm)), replace=False)]
    cands = []
    near = np.linalg.norm(Pall[:, :2] - mxy, axis=1) < 0.25      # hand points that can reach the table near the mug
    for a in np.arange(-0.06, 0.0601, 0.008):
        for b in np.arange(-0.04, 0.0401, 0.004):
            for c in np.arange(-0.05, 0.0501, 0.01):
                sh = base + a * f + b * nrm + c * lat
                if mug_sd(Pall + sh, mug_pose).min() < 0.0008:
                    continue
                if (Pall[near, 2] + sh[2]).min() < z_table + 0.006:   # whole open hand above the table (hard)
                    continue
                gp = float(mug_sd(Pp + sh, mug_pose).min())
                cands.append((abs(gp - 0.003) + 0.05 * np.linalg.norm(sh - base), sh, gp))
    cands.sort(key=lambda x: x[0])
    best = None
    for _, sh, gp in cands[:25]:
        alpha, touched, gaps, q, Hc = _closure(mug_pose, sh, z_table)
        Pc = np.concatenate(list(Hc.values()))
        low = float(Pc[np.linalg.norm(Pc[:, :2] - mxy, axis=1) < 0.15, 2].min()) - z_table
        pen = min(gaps.values())
        sc = abs(gp - 0.003) + sum((min(g, 0.03) if touched[k] else 0.03) for k, g in gaps.items()) + 0.1 * np.linalg.norm(sh - base) \
            + (1.0 if low < 0.006 else 0.0) + (0.05 if pen < 0.0005 else 0.0)    # >= 8 mm above the table: the table's
        # physics contact offset otherwise stops a closing finger (IMG_0838 thumb stalled 36 mm off the mug at 2.7 mm)
        if best is None or sc < best[0]:
            best = (sc, sh, q, dict(closure={k: round(v, 2) for k, v in alpha.items()}, touched=touched,
                                    finger_gap_mm={k: round(1000 * v, 1) for k, v in gaps.items()},
                                    palm_gap_mm=round(1000 * gp, 1), table_clear_mm=round(1000 * low, 1), candidates=len(cands)))
    set_hand_joints(keep)
    if best is not None:
        best[2].update(th0)        # thumb base rotation frozen at the grasp too (retargeting would keep turning it)
    if best is None:                                             # no clean seat: fall back to the pocket, no shift search
        print("[replay] fit_grasp: no penetration-free seat found", flush=True)
        return base, {j: OPEN[j] + 0.6 * (CLOSED[j] - OPEN[j]) for js in FINGER_J.values() for j in js}, dict(candidates=0)
    if os.environ.get("GRASP_DEBUG"):
        print("[graspdbg]", best[3], "shift", best[1].round(3), "pocket shift", base.round(3), flush=True)
    return best[1], best[2], best[3]


left_mask = torch.tensor([n.startswith("left") for n in hand_names], device=dev)
ORIGIN = env.scene.env_origins[0].cpu().numpy()
# Joints left out of the IK are only weakly held by their actuators, so table contacts could spin the torso.
# Hard-lock them with tight joint limits.
if args.waist != "full":
    lock = ["waist_yaw_joint", "waist_roll_joint"] + (["waist_pitch_joint"] if args.waist == "locked" else [])
    ids = [robot.joint_names.index(n) for n in lock]
    lim = robot.data.joint_pos_limits[:, ids].clone(); lim[..., 0] = -0.005; lim[..., 1] = 0.005
    robot.write_joint_position_limit_to_sim(lim, joint_ids=ids)
marker = None
if args.debug_marker:
    from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
    marker = VisualizationMarkers(VisualizationMarkersCfg(prim_path="/Visuals/mug_dbg", markers={"s": sim_utils.SphereCfg(
        radius=0.015, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 1.0, 0.0), emissive_color=(0.0, 1.0, 0.0)))}))
print("[replay] palm body:", palm_name, "| hand joints:", hand_names, flush=True)


def slerp(q0, q1, w):
    q0 = q0 / np.linalg.norm(q0); q1 = q1 / np.linalg.norm(q1); d = float(q0 @ q1)
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + w * (q1 - q0); return q / np.linalg.norm(q)
    th = np.arccos(d)
    return (np.sin((1 - w) * th) * q0 + np.sin(w * th) * q1) / np.sin(th)


def _slerp_wxyz(q0, q1, w):
    if q0 @ q1 < 0:
        q1 = -q1
    th = np.arccos(np.clip(q0 @ q1, -1, 1))
    if th < 1e-6:
        return q0.copy()
    q = (np.sin((1 - w) * th) * q0 + np.sin(w * th) * q1) / np.sin(th)
    return q / np.linalg.norm(q)


def rot_hand(Jr, rv, w):
    """Rotate OpenXR hand joints (N,26,7: xyz + wxyz) about each frame's wrist by the rotation vector w[i] * rv."""
    out = Jr.copy(); th = np.linalg.norm(rv)
    if th < 1e-6:
        return out
    k = rv / th
    for i in np.where(w > 1e-4)[0]:
        a = w[i] * th; K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        R = np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K
        c = Jr[i, 1, :3]                                   # OpenXR joint 1 = wrist
        out[i, :, :3] = c + (Jr[i, :, :3] - c) @ R.T
        qr = np.r_[np.cos(a / 2), np.sin(a / 2) * k]
        q = Jr[i, :, 3:7]
        out[i, :, 3:7] = np.stack([qr[0] * q[:, 0] - qr[1:] @ q[:, 1:].T,
                                   *(qr[0] * q[:, 1:] + q[:, :1] * qr[1:] + np.cross(qr[1:], q[:, 1:])).T], 1)
    return out


def pose_w(i):
    """Body pose in the env-local frame: x y z qw qx qy qz."""
    p = robot.data.body_link_pose_w[0, i].cpu().numpy().copy(); p[:3] -= ORIGIN; return p


def obj_pose(obj):
    p = obj.data.root_pose_w[0].cpu().numpy().copy(); p[:3] -= ORIGIN; return p


def set_pose(obj, p, q=(1, 0, 0, 0)):
    st = torch.tensor([[*p, *q]], dtype=torch.float32, device=dev); st[:, :3] += env.scene.env_origins[0]
    obj.write_root_pose_to_sim(st); obj.write_root_velocity_to_sim(torch.zeros(1, 6, device=dev))


def mat(p):
    p = torch.as_tensor(np.asarray(p, dtype=np.float32))
    return mu.make_pose(p[None, :3], mu.matrix_from_quat(p[None, 3:]))


def run_episode(path):
    D = np.load(path); meta = json.loads(str(D["meta"])); clip = meta["clip"]
    dz = args.table_z - meta["table_top_z"]
    T = D["t"]; N = len(T)
    # workspace placement: same rigid shift for hands AND objects (keeps every contact relation intact)
    if args.ws_shift is not None:
        dxy = list(args.ws_shift)
    else:
        mw, sw = np.array(meta.get("mug_w", meta["saucer_w"])), np.array(meta["saucer_w"])
        dxy = [0.06 - 0.5 * (mw[0] + sw[0]), min(0.12, args.ws_y_max - max(mw[1], sw[1]))]
        # every object's whole footprint on the table (saucer radius ~5 cm) + 1 cm margin
        dxy[1] = max(dxy[1], TABLE_NEAR + 0.06 - min(mw[1], sw[1]))
    shift = np.array([dxy[0], dxy[1], args.table_z - meta["table_top_z"]])
    J = {s: D[f"joints_{s}"].copy() for s in ("left", "right")}
    CAM_W = (D["cam_pos_w"], D["cam_quat_w"]) if "cam_pos_w" in D.files else None
    for s in J:
        J[s][..., :3] += shift
    W = {s: D[f"blend_{s}"].copy() for s in ("left", "right")}
    if args.left == "rest":
        W["left"][:] = 0.0
    sauc = np.array(meta["saucer_w"]) + shift
    mug0 = np.array(meta.get("mug_w", [0.0, 0.3, meta["table_top_z"]])) + shift
    yaw = np.deg2rad(150.0)                       # handle toward robot-left/back, as in the clips
    q_mug = np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
    g_t, r_t = meta.get("grasp_t"), meta.get("release_t")
    sim = {"workspace_shift_xy": [round(float(dxy[0]), 3), round(float(dxy[1]), 3)]}
    ss = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))
    grip = {"q": None, "pre": 1.0}       # pre: how far the fingers open on the way in (1 = fully open)
    rh = [(k, n) for k, n in enumerate(hand_names) if n.startswith("right_hand")]
    wgrip = np.zeros(N)
    if g_t is not None and r_t is not None:          # fingers: retargeted -> wrap, done 0.25 s before the grasp, back after release
        # closing finishes 0.25 s before the grasp so the finger PD has settled when the mug is picked up
        wgrip = np.where(T <= r_t, ss((T - (g_t - 0.7)) / 0.5), 1 - ss((T - r_t) / 0.4))
    # grasp like a person: fingers open wide on the way in (1.5-1.2 s before the grasp, while the hand is still away
    # from the mug), the hand comes straight in to its grip pose and stops (0.7 s before), and only then do the
    # fingers close (0.7 -> 0.2 s before the grasp; 0.2 s for the finger PD to settle)
    wopen = np.zeros(N) if g_t is None else np.where(T <= g_t, ss((T - (g_t - 1.5)) / 0.3), 0.0)

    def action(i, rest):
        data = {DeviceBase.TrackingTarget.HAND_LEFT: dict(zip(HAND_JOINT_NAMES, J["left"][i])),
                DeviceBase.TrackingTarget.HAND_RIGHT: dict(zip(HAND_JOINT_NAMES, J["right"][i])),
                DeviceBase.TrackingTarget.HEAD: np.array([0, 0, 1.4, 1, 0, 0, 0.0])}
        a = ret.retarget(data).clone()
        for s, sl in (("left", slice(0, 7)), ("right", slice(7, 14))):
            w = float(W[s][i]); tgt = a[sl].cpu().numpy(); r = rest[s]
            a[sl] = torch.tensor(np.r_[(1 - w) * r[:3] + w * tgt[:3], slerp(r[3:], tgt[3:], w)], dtype=torch.float32, device=dev)
        hw = torch.where(left_mask, torch.tensor(float(W["left"][i]), device=dev), torch.tensor(float(W["right"][i]), device=dev))
        a[14:] = a[14:] * hw
        if grip["q"] is not None and args.grip == "wrap" and (wgrip[i] > 0 or wopen[i] > 0):
            for k, n in rh:
                if n in grip["q"]:
                    qo = OPEN.get(n, grip["q"][n])          # thumb_0 keeps its grip value (frozen)
                    qo = grip["q"][n] + grip["pre"] * (qo - grip["q"][n])   # pre-shape: open only as wide as the mug allows
                    wr = float(W["right"][i]) if T[i] < g_t else 1.0; wr = wr ** 2 if "thumb" in n else wr   # thumb opens last
                    wo = wopen[i] * wr; wg = wgrip[i] * wr   # follow the arm ease-in
                    a[14 + k] = (1 - wo) * a[14 + k] + wo * qo                                     # from rest
                    a[14 + k] = (1 - wg) * a[14 + k] + wg * grip["q"][n]
        return a

    def prepare(mug_xy):
        # This env has no reset event, so env.reset() does NOT restore joints: do it explicitly (before env.reset(),
        # whose Pink null-space posture target is taken from the current joint state), and refresh kinematics.
        for _ in range(2):
            robot.write_joint_state_to_sim(robot.data.default_joint_pos, robot.data.default_joint_vel)
            robot.set_joint_position_target(robot.data.default_joint_pos)
            robot.write_data_to_sim(); env.sim.step(render=False); env.scene.update(env.physics_dt)
        env.reset()
        set_pose(saucer, [sauc[0], sauc[1], args.table_z + 0.001])
        set_pose(mug, [mug_xy[0], mug_xy[1], args.table_z + MUG_Z0 + 0.001], q_mug)
        rest = {s: pose_w(bid[f"{s}_wrist_yaw_link"]) for s in ("left", "right")}
        ra = torch.tensor(np.r_[rest["left"], rest["right"], np.zeros(len(hand_names))], dtype=torch.float32, device=dev)
        for _ in range(25):
            env.step(ra[None])
        return {s: pose_w(bid[f"{s}_wrist_yaw_link"]) for s in ("left", "right")}

    # Dry run (no rendering) to fit the replay to the ROBOT's hand rather than the human's.  The mug stays where it
    # was in the video; the robot hand comes to it the way the human hand did:
    #  1) at grasp_t: slide the hand along the human palm->mug direction until its collision mesh touches the mug,
    #     close each Dex3 finger onto the mug (fit_grasp), and blend that shift in over the last 1 s of the reach;
    #  2) attach the mug at that real hand-mug relation and carry it to release_t -> landing error vs. saucer centre;
    #  3) correct the right-hand targets frame by frame so the carried mug follows the HUMAN's mug path (bent to start
    #     at the mug and end on the saucer), and rotate the hand so the rigidly held mug is upright at set-down.
    #  Fixed-point iterations on all of them; the best measured pass is replayed.
    if g_t is not None and r_t is not None:
        ig, ir = int(np.searchsorted(T, g_t)), int(np.searchsorted(T, r_t))
        wcarry = np.where(T <= r_t, ss((T - g_t) / max(r_t - g_t, 1e-3)), 1 - ss((T - r_t) / 1.0))
        wpre = np.where(T <= g_t, ss((T - (g_t - 1.0)) / 1.0), np.where(T <= r_t, 1.0, 1 - ss((T - r_t) / 1.0)))
        o = np.array(meta["source"].get("mug_offset", [0.0, 0.1]))          # human palm -> mug at grasp (table frame)
        u = np.array([-o[1], o[0]]); u /= max(np.linalg.norm(u), 1e-6)       # table -> world (yaw +90 deg)
        J_right0 = J["right"].copy(); dgr = np.zeros(3); twarp = np.zeros(3); tilt_rv = np.zeros(3)
        C = np.zeros((N, 3))                              # per-frame hand correction (carry), world
        A = np.zeros((N, 3))                              # per-frame approach correction (reach): keeps the hand out of the mug
        # the approach starts when the human hand comes within 10 cm of its grasp position (the grasp instant is
        # the closest fingertip approach just before lift-off, so the hand is often at the mug well before it)
        dw = np.linalg.norm(J_right0[:ig, 1, :3] - J_right0[ig, 1, :3], axis=1); far = np.where(dw > 0.10)[0]
        T_IN = float(np.clip(g_t - (T[far[-1]] if len(far) else T[0]) + 0.15, 0.9, 4.0))
        wopen[:] = np.where(T <= g_t, ss((T - (g_t - T_IN - 0.9)) / 0.3), 0.0)    # fingers open before the approach
        sim["approach_s"] = round(T_IN, 2)
        NR = int((T_IN + 1.0) / env.step_dt)
        lock = None                                       # grip (palm rel. mug, fingers) locked once reached
        app_dir = [None]                                  # approach direction (unit, world), measured at the grip pose

        def best_approach_dir(res):
            """Widest finger pre-shape (fraction of the way from the grip to fully OPEN) and the direction the hand can
            back off 0-8 cm with it, keeping >= 3 mm from the mug along the whole approach line (straight off the
            palm, out from the mug, tilted up, or straight up).  A sideways grip with the fingers wide open often
            cannot clear the mug wall, so the hand comes in partly pre-shaped, like a person's."""
            cur = {j: float(robot.data.joint_pos[0, robot.joint_names.index(j)]) for js in FINGER_J.values() for j in js}
            _, Rw = link_T("right_wrist_yaw_link"); back = -Rw[:, 1]
            h = np.r_[pose_w(bid["palm"])[:2] + res[:2] - mugP[:2], 0.0]; h /= max(np.linalg.norm(h), 1e-6)
            z = np.r_[0, 0, 1.0]; C_ = []
            for base_v in (back, h):
                for el in (0.0, 0.35, 0.7, 1.05):
                    v = base_v * np.cos(el) + z * np.sin(el); C_.append(v / np.linalg.norm(v))
            C_.append(z)
            qg = grip["q"] or {}
            best_all = None
            for al in (1.0, 0.8, 0.6, 0.45, 0.3, 0.2, 0.1, 0.0):
                set_hand_joints({j: qg.get(j, OPEN[j]) + al * (OPEN[j] - qg.get(j, OPEN[j])) for j in OPEN})
                P = np.concatenate(list(hand_pts().values())) + res
                clr = lambda v: min(float(mug_sd(P + d * v, mugP).min()) for d in (0.0, 0.01, 0.02, 0.03, 0.045, 0.06, 0.07, 0.08))
                sc = [(clr(v), k) for k, v in enumerate(C_)]; c, k = max(sc)
                if best_all is None or c > best_all[0] + 1e-4:
                    best_all = (c, k, al)
                if c >= 0.003:
                    best_all = (c, k, al); break
            set_hand_joints(cur)
            grip["pre"] = best_all[2]; sim["pre_shape_open"] = best_all[2]; sim["approach_clear_mm"] = round(1000 * best_all[0], 1)
            return C_[best_all[1]]                       # reach window checked before the grasp
        mugP = np.r_[mug0[0], mug0[1], args.table_z + MUG_Z0 + 0.001, q_mug]

        def approach_line(Jr, D=0.07, t_hold=0.7, t_bl=0.6):
            t_in = T_IN
            """Last `t_in` s of the reach: the hand target slides in a straight line to its grip pose (the target at the
            grasp instant), from D out along the mug->hand direction (horizontal, tilted 20 deg up), and holds there for
            the last `t_hold` s - the WHOLE hand pose (orientation too) is the grasp-instant pose.  Blended in from the
            human path over the 0.3 s before that."""
            out = Jr.copy(); tg = Jr[ig, 1, :3]
            n = np.r_[tg[:2] - mug0[:2], 0.0]; n /= max(np.linalg.norm(n), 1e-6); n = n * np.cos(0.35) + np.r_[0, 0, np.sin(0.35)]
            if app_dir[0] is not None:                    # measured best way out (see the dry run)
                n = app_dir[0]
            for i in range(max(0, ig - int((t_in + t_bl) / env.step_dt)), ig):
                b = ss((T[i] - (g_t - t_in - t_bl)) / t_bl)
                d = D * ss((g_t - t_hold - T[i]) / (t_in - t_hold))
                out[i, :, :3] = (1 - b) * Jr[i, :, :3] + b * (Jr[ig, :, :3] + d * n)
                for j in range(Jr.shape[1]):
                    out[i, j, 3:7] = _slerp_wxyz(Jr[i, j, 3:7], Jr[ig, j, 3:7], b)
            return out
        sim["side_grip_rot_deg"] = 0.0                    # the hand keeps the human's orientation
        # upright correction (if the rigidly held mug would land tilted) only over the last 0.6 s before set-down
        wtilt = np.where(T <= r_t, ss((T - (r_t - 0.6)) / 0.5), 1 - ss((T - r_t) / 0.6))
        # the human's carried-mug path (base centre) in this workspace; the robot's mug is fitted to follow it
        HP = None
        if "mug_path_w" in D.files:
            hp = D["mug_path_w"] + shift; okp = np.isfinite(hp).all(1)
            if okp[ig:ir + 1].mean() > 0.6:
                HP = np.stack([np.interp(T, T[okp], hp[okp, j]) for j in range(3)], 1)
        landT = np.r_[sauc[:2], args.table_z + SAUCER_H + MUG_Z0 + 0.001]
        baseT = np.r_[mug0[:2], args.table_z + MUG_Z0 + 0.001]
        sc_ = ss((T - g_t) / max(r_t - g_t, 1e-3))
        if HP is not None:     # human path, bent smoothly so it starts exactly at the mug and ends on the saucer
            TGT = HP + (1 - sc_)[:, None] * (baseT - HP[ig]) + sc_[:, None] * (landT - HP[ir])
        ker = np.exp(-0.5 * (np.arange(-15, 16) / 6.0) ** 2); ker /= ker.sum()     # sigma 0.12 s at 50 Hz
        smooth = lambda x: np.stack([np.convolve(np.pad(x[:, j], 15, mode="edge"), ker, "valid") for j in range(3)], 1)
        passes = []
        for it in range(int(os.environ.get('DRY_ITERS', 9))):   # fixed-point iterations
            pre0, ad0 = grip["pre"], app_dir[0]           # what this pass approaches with
            J["right"] = J_right0.copy()
            J["right"] = rot_hand(J["right"], twarp, wtilt)        # stand the held mug upright at set-down
            J["right"][..., :3] += wpre[:, None, None] * dgr
            J["right"][..., :3] += C[:, None, :]
            J["right"] = approach_line(J["right"]); J["right"][..., :3] += A[:, None, :]
            rest = prepare([5.0, 5.0])                    # real mug parked out of the way
            off_v = None; res = np.zeros(3); palms = {}; reach = {}
            for i in range(min(ir + 1, N)):
                act = action(i, rest); env.step(act[None])
                if ig - NR <= i < ig:        # hand vs the (parked) mug's real pose: depth and outward direction
                    Pr = np.concatenate(list(hand_pts().values())); dr = mug_sd(Pr, mugP); kk = int(np.argmin(dr))
                    if os.environ.get("REACH_DEBUG") and i % 3 == 0:
                        _hp = hand_pts(); _lk = min(_hp, key=lambda b: mug_sd(_hp[b], mugP).min())
                        _wt = act[7:14].cpu().numpy(); _wc = pose_w(bid["right_wrist_yaw_link"])
                        _qe = np.degrees(2 * np.arccos(min(1.0, abs(float(np.dot(_wt[3:7], _wc[3:7]))))))
                        print(f"[reachdbg2] it {it} t {T[i] - g_t:+.2f} worst {1000 * dr[kk]:6.1f} {_lk} wrist_err {1000 * np.linalg.norm(_wt[:3] - _wc[:3]):5.1f}mm {_qe:4.1f}deg "
                              f"tgt {np.round(_wt[:3], 3)} cur {np.round(_wc[:3], 3)} mug {np.round(mugP[:3], 3)} pre {grip['pre']}", flush=True)
                    if dr[kk] < 0.004:
                        ee = np.eye(3) * 1e-3
                        gr = np.array([(mug_sd((Pr[kk] + e)[None], mugP)[0] - mug_sd((Pr[kk] - e)[None], mugP)[0]) for e in ee])
                        reach[i] = (float(dr[kk]), gr / max(np.linalg.norm(gr), 1e-9))
                    else:
                        reach[i] = (float(dr[kk]), np.zeros(3))
                if i == ig:
                    if lock is not None:     # keep the grip found earlier: only bring the hand to it
                        res = mugP[:3] + lock[0] - pose_w(bid["palm"])[:3]; q, info = dict(lock[1]), lock[2]
                    else:
                        res, q, info = fit_grasp(np.r_[mug0[0], mug0[1], args.table_z + MUG_Z0 + 0.001, q_mug], args.table_z)
                        if np.linalg.norm(res) < 0.008:
                            lock = (pose_w(bid["palm"])[:3] + res - mugP[:3], dict(q), info)
                    grip["q"] = q; sim["grip"] = info
                    app_dir[0] = best_approach_dir(res)
                    off_v = torch.linalg.inv(mat(pose_w(bid["palm"]) + np.r_[res, 0, 0, 0, 0])) @ \
                        mat(np.r_[mug0[0], mug0[1], args.table_z + MUG_Z0 + 0.001, q_mug])
                if off_v is not None and i >= ig:
                    palms[i] = pose_w(bid["palm"])
            if off_v is None:
                break
            idx = np.arange(ig, ir + 1)
            RM = np.array([mu.unmake_pose(mat(palms[i]) @ off_v)[0][0].numpy() for i in idx])   # robot mug path
            lp, lR = mu.unmake_pose(mat(palms[ir]) @ off_v)
            land = lp[0].numpy(); zm = lR[0].numpy()[:, 2]
            # tilt of the (rigidly held) mug at release -> rotate the whole HAND target to stand it upright
            ax = np.cross(zm, [0, 0, 1.0]); sn = np.linalg.norm(ax)
            tilt_rv = ax / sn * np.arctan2(sn, zm[2]) if sn > 1e-6 else np.zeros(3)
            # landing target: mug centred on the saucer AND standing on it (base on the table) at the release instant
            err = landT - land; e = float(np.linalg.norm(err))
            if HP is not None:
                E = TGT[idx] - RM
            else:              # no human mug path: old behaviour (ramp the release error in over the carry)
                E = sc_[idx, None] * err[None]
            path_p90 = float(np.percentile(np.linalg.norm(E, axis=1), 90))
            tilt_now = float(np.degrees(np.linalg.norm(tilt_rv)))
            settled = np.linalg.norm(res) < 0.006
            reach_min = min([v[0] for v in reach.values()], default=1.0)
            if os.environ.get("REACH_DEBUG") and reach:
                _bad = sorted([(round(1000 * v[0], 1), round(T[i] - g_t, 2)) for i, v in reach.items()])[:6]
                print(f"[reachdbg] it {it} app_dir {None if app_dir[0] is None else np.round(app_dir[0], 2)} worst {_bad} A_max {1000 * np.linalg.norm(A, axis=1).max():.0f}", flush=True)
            score = e + 0.002 * tilt_now + 0.25 * path_p90 + (0.0 if settled else 1.0) + 2.0 * max(0.0, 0.001 - reach_min)
            passes.append(dict(score=score, e=e, it=it, dgr=dgr.copy(), C=C.copy(), twarp=twarp.copy(),
                               q=dict(grip["q"]), pre=pre0, ad=ad0, info=sim.get("grip"), path=path_p90, res=res.copy(), A=A.copy(), reach=reach_min))
            sim[f"landing_err_iter{it}"] = round(e, 4); sim[f"mug_path_err_p90_iter{it}"] = round(path_p90, 4)
            sim[f"grasp_residual_iter{it}"] = round(float(np.linalg.norm(res)), 4)
            sim[f"release_tilt_deg_iter{it}"] = round(tilt_now, 1); sim[f"reach_min_gap_mm_iter{it}"] = round(1000 * reach_min, 1)
            print(f"[replay] {clip} dry-run iter {it}: landing err {e * 100:.1f} cm, mug path err p90 {path_p90 * 100:.1f} cm, "
                  f"tilt {tilt_now:.1f} deg, grasp residual {np.linalg.norm(res) * 1000:.0f} mm", flush=True)
            if (e < 0.012 and path_p90 < 0.02 and np.linalg.norm(res) < 0.004 and tilt_now < 4 and reach_min > 0.001) or it == int(os.environ.get('DRY_ITERS', 9)) - 1:
                break
            twarp = twarp + tilt_rv                       # small-angle composition (tilts of a few-20 deg)
            dgr = dgr + res
            # per-frame correction: robot mug onto the human mug path (smoothed; eased in over the first 0.3 s of
            # the carry so the hand does not jump at the grasp; held at release, faded out over 1 s after it)
            dC = np.zeros((N, 3)); dC[idx] = E
            dC[ir + 1:] = E[-1]
            dC = smooth(dC)
            dC *= np.where(T <= r_t, ss((T - g_t) / 0.3), 1 - ss((T - r_t) / 1.0))[:, None]
            C = C + 0.9 * dC
            # approach: push the hand out along the mug surface normal wherever it would enter the mug (3 mm margin);
            # smoothed, and zero from 0.7 s before the grasp (hand holding at the grip pose while the fingers close)
            dA = np.zeros((N, 3))
            for i, (dmin, gdir) in reach.items():
                if dmin < 0.003:
                    dA[i] = (0.003 - dmin) * gdir
            dA = smooth(dA) * 4.0             # smoothing spreads (and lowers) the peak; 2.5 restores ~its depth
            dA *= np.where(T < g_t - 0.7, ss((g_t - 0.7 - T) / 0.15), 0.0)[:, None]   # zero once the hand holds at the grip pose
            if np.linalg.norm(res) < 0.008:   # intrusions measured with an unsettled grip pose are not the approach's fault
                A = A + dA
                nA = np.linalg.norm(A, axis=1, keepdims=True); A *= np.minimum(1.0, 0.04 / np.maximum(nA, 1e-9))
            nC = np.linalg.norm(C, axis=1, keepdims=True); C *= np.minimum(1.0, 0.25 / np.maximum(nC, 1e-9))
        # Replay exactly the best MEASURED pass (its grip, grasp shift, correction and tilt warp together).  A late
        # pass can diverge when the IK hits joint limits (IMG_0834: arm flip at pass 6).
        if passes:
            bp = min(passes, key=lambda d: d["score"])
            dgr, C, twarp, e, A = bp["dgr"], bp["C"], bp["twarp"], bp["e"], bp["A"]
            sim["reach_min_gap_dryrun_mm"] = round(1000 * bp["reach"], 1); sim["approach_push_max_mm"] = round(1000 * float(np.linalg.norm(A, axis=1).max()), 1)
            grip["q"] = bp["q"]; grip["pre"] = bp["pre"]; app_dir[0] = bp["ad"]; sim["pre_shape_open"] = bp["pre"]
            sim["grip"] = bp["info"]; res = np.zeros(3)
            J["right"] = rot_hand(J_right0.copy(), twarp, wtilt)
            J["right"][..., :3] += wpre[:, None, None] * dgr
            J["right"][..., :3] += C[:, None, :]
            J["right"] = approach_line(J["right"]); J["right"][..., :3] += A[:, None, :]
            sim["dryrun_pass_used"] = bp["it"]; sim["mug_path_err_p90"] = round(bp["path"], 4)
            # If the arm cannot bring the hand the last few mm/cm to the fitted grasp pose (IK at its reach / joint
            # limits: residual stalls over the passes), the fingers were closed for a pose the hand never reaches and
            # would sink into the mug.  Instead start the mug that residual away on the table, so the hand meets it in
            # exactly the fitted relation (the dry run already measured the carry with that relation).
            rr = bp["res"]
            if np.linalg.norm(rr[:2]) > 0.003:
                mug0 = mug0 - np.r_[rr[0], rr[1], 0.0]
            sim["mug_start_shift_mm"] = (1000 * np.r_[rr[0], rr[1], 0.0]).round(1).tolist() if np.linalg.norm(rr[:2]) > 0.003 else [0.0, 0.0, 0.0]
            sim["grasp_unreached_z_mm"] = round(1000 * float(rr[2]), 1)
            print(f"[replay] {clip} using dry-run pass {bp['it']} (landing {bp['e'] * 100:.1f} cm, path p90 {bp['path'] * 100:.1f} cm)", flush=True)
        sim["landing_err_dryrun"] = round(e, 4)
        sim["grasp_shift_xyz"] = (dgr + res).round(3).tolist()
        sim["carry_warp_xy"] = float(np.linalg.norm(C[ig:ir + 1, :2], axis=1).max()); sim["carry_warp_z"] = float(np.abs(C[ig:ir + 1, 2]).max())
        sim["mug_path_human"] = HP is not None
        sim["human_approach_dir_w"] = u.round(3).tolist()

    rest = prepare(mug0)
    frames, log = [], {k: [] for k in ("t", "q", "target_l", "target_r", "wrist_l", "wrist_r", "palm", "mug")}
    attached, released, off = False, False, None
    t0 = time.time()
    for i in range(N):
        a = action(i, rest)
        if args.record and CAM_W is not None:
            mc = env.scene["match_cam"]
            mc.set_world_poses(torch.tensor(CAM_W[0][i][None] + shift[None], dtype=torch.float32, device=dev) + env.scene.env_origins[:1],
                               torch.tensor(CAM_W[1][i][None], dtype=torch.float32, device=dev), convention="ros")   # ros = OpenCV axes
            if os.environ.get("CAM_DEBUG") and i in (0, N // 2):
                print("[camdbg] set", (CAM_W[0][i] + shift).round(3), CAM_W[1][i].round(3), "| read pos", (mc.data.pos_w[0].cpu().numpy() - ORIGIN).round(3),
                      "quat_world", mc.data.quat_w_world[0].cpu().numpy().round(3), "quat_ros", mc.data.quat_w_ros[0].cpu().numpy().round(3), flush=True)
        env.step(a[None])
        palm = pose_w(bid["palm"])
        if args.grasp == "attach" and g_t is not None:
            if not attached and not released and T[i] >= g_t:
                mp = obj_pose(mug)
                off = torch.linalg.inv(mat(palm)) @ mat(mp); attached = True
                # final check on the ACTUAL hand (PD-driven fingers and the tracked wrist end a few mm from the fit):
                # any finger closer than 1.5 mm to (or inside) the mug is opened just enough to stand 2.5 mm off
                if grip["q"] is not None:
                    reopen = {}
                    for f, js in FINGER_J.items():
                        fpts = lambda: np.concatenate([v for l, v in hand_pts().items() if l in FINGER_L[f]])
                        if float(mug_sd(fpts(), mp).min()) >= 0.0015:
                            continue
                        qa = {j: float(robot.data.joint_pos[0, robot.joint_names.index(j)]) for j in js}
                        lo, hi = 0.0, 1.0                       # fraction of the way from the current pose to OPEN
                        for _ in range(7):
                            mid = 0.5 * (lo + hi)
                            set_hand_joints({j: qa[j] + mid * (OPEN[j] - qa[j]) for j in js})
                            if float(mug_sd(fpts(), mp).min()) >= 0.0025:
                                hi = mid
                            else:
                                lo = mid
                        qn = {j: qa[j] + hi * (OPEN[j] - qa[j]) for j in js}
                        set_hand_joints(qn); grip["q"].update(qn); reopen[f] = round(hi, 3)
                    sim["attach_finger_reopen"] = reopen
                Hp = hand_pts()       # render-mesh points; mug closed over its opening (negative = visibly inside)
                sim["hand_mug_gap_mm"] = round(1000 * float(mug_sd(np.concatenate(list(Hp.values())), mp).min()), 1)
                sim["palm_gap_mm"] = round(1000 * float(mug_sd(np.concatenate([Hp[k] for k in ("right_hand_palm_link", "right_wrist_yaw_link") if k in Hp]), mp).min()), 1)
                sim["finger_gap_mm"] = {f: round(1000 * float(mug_sd(np.concatenate([Hp[l] for l in FINGER_L[f] if l in Hp]), mp).min()), 1)
                                        for f in FINGER_L}
                dv = mp[:2] - palm[:2]; dv /= max(np.linalg.norm(dv), 1e-6)
                if "human_approach_dir_w" in sim:
                    sim["approach_dir_err_deg"] = round(float(np.degrees(np.arccos(np.clip(dv @ np.array(sim["human_approach_dir_w"]), -1, 1)))), 1)
            if attached and r_t is not None and T[i] >= r_t:
                mp = obj_pose(mug); yaw_now = 2 * np.arctan2(mp[6], mp[3])
                on_saucer = np.linalg.norm(mp[:2] - sauc[:2]) < 0.05
                set_pose(mug, [mp[0], mp[1], args.table_z + MUG_Z0 + 0.001 + (SAUCER_H if on_saucer else 0.0)],
                         [np.cos(yaw_now / 2), 0, 0, np.sin(yaw_now / 2)])
                attached, released = False, True
                sim["mug_to_saucer_xy_at_release"] = float(np.linalg.norm(mp[:2] - sauc[:2]))
                sim["mug_height_above_table_at_release_mm"] = round(1000 * float(mp[2] - (args.table_z + SAUCER_H + MUG_Z0 + 0.001)), 1)
            if not attached and not released and T[i] >= g_t - sim.get("approach_s", 0.9) - 1.0 and i % 5 == 0:     # ... and over the whole approach
                Hr = hand_pts(); mpr = obj_pose(mug)
                cg = float(mug_sd(np.concatenate(list(Hr.values())), mpr).min())
                sim["reach_min_gap_mm"] = min(sim.get("reach_min_gap_mm", 1e9), round(1000 * cg, 1))
                sim.setdefault("reach_trace", []).append([round(T[i] - g_t, 2)] + [round(1000 * float(mug_sd(Hr[l], mpr).min()), 1) for l in Hr])
                sim["reach_trace_links"] = list(Hr)
            if attached and i % 5 == 0:     # visible hand-mug clearance through the whole carry
                cg = float(mug_sd(np.concatenate(list(hand_pts().values())), obj_pose(mug)).min())
                sim["carry_min_gap_mm"] = min(sim.get("carry_min_gap_mm", 1e9), round(1000 * cg, 1))
            if attached:
                p, R = mu.unmake_pose(mat(palm) @ off)
                p = p[0].numpy(); q = mu.quat_from_matrix(R)[0].numpy()
                # teleport AND give the mug the palm's rigid-body velocity, so PhysX actually moves it (pure
                # teleports were not propagated to the renderer and the mug vanished during the carry)
                v_p = robot.data.body_link_lin_vel_w[0, bid["palm"]].cpu().numpy()
                w_p = robot.data.body_link_ang_vel_w[0, bid["palm"]].cpu().numpy()
                v_m = v_p + np.cross(w_p, p - palm[:3])
                mt = os.environ.get("MUG_TEST")
                if mt == "up":
                    p = palm[:3] + np.array([0, 0, 0.15]); q = np.array([1.0, 0, 0, 0])
                elif mt == "yaw":
                    yw = 2 * np.arctan2(q[3], q[0]); q = np.array([np.cos(yw / 2), 0, 0, np.sin(yw / 2)])
                # velocity-only tracking (no per-step teleport): feed-forward palm motion + feedback on pose error
                cur = obj_pose(mug); dt = env.step_dt
                v_cmd = v_m + (p - cur[:3]) / dt
                q_err = mu.quat_mul(torch.tensor(q[None]), mu.quat_inv(torch.tensor(cur[None, 3:])))
                w_cmd = w_p + mu.axis_angle_from_quat(q_err)[0].numpy() / dt
                mug.write_root_velocity_to_sim(torch.tensor([[*v_cmd, *w_cmd]], dtype=torch.float32, device=dev))
            else:
                mp = obj_pose(mug); set_pose(mug, mp[:3].tolist(), mp[3:].tolist())   # pinned (zero velocity)

        if os.environ.get("MUG_DEBUG") and attached and abs(T[i] - 4.45) < 0.011:
            import omni.usd
            from pxr import UsdGeom, Usd
            st = omni.usd.get_context().get_stage()
            prim = st.GetPrimAtPath("/World/envs/env_0/Object")
            xf = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            print("[mugdbg] buffer", mug.data.root_pose_w[0].cpu().numpy().round(4))
            print("[mugdbg] physx ", mug.root_physx_view.get_transforms()[0].cpu().numpy().round(4), "(xyzw)")
            print("[mugdbg] usd   ", [round(v, 4) for v in xf.ExtractTranslation()], "valid", prim.IsValid())
            try:
                from omni.physx import get_physx_interface
                print("[mugdbg] fabric/rt pose", get_physx_interface().get_rigidbody_transformation("/World/envs/env_0/Object"))
            except Exception as e:
                print("[mugdbg] rt err", e)
        if marker is not None:
            marker.visualize(translations=mug.data.root_pose_w[:, :3] + torch.tensor([0, 0, 0.03], device=dev))
        log["t"].append(T[i]); log["q"].append(robot.data.joint_pos[0].cpu().numpy())
        log["target_l"].append(a[:7].cpu().numpy()); log["target_r"].append(a[7:14].cpu().numpy())
        log["wrist_l"].append(pose_w(bid["left_wrist_yaw_link"])); log["wrist_r"].append(pose_w(bid["right_wrist_yaw_link"]))
        log["palm"].append(palm); log["mug"].append(obj_pose(mug))
        if args.record:
            ext = env.render()
            cam = "match_cam" if CAM_W is not None else "ego_cam"
            ego = env.scene[cam].data.output["rgb"][0, ..., :3].cpu().numpy()
            import cv2
            ego = cv2.resize(ego, (ext.shape[1], ext.shape[0]))
            frames.append(np.hstack([ext, ego]))
        if not app.is_running():
            break

    L = {k: np.array(v) for k, v in log.items()}
    vr = W["right"][:len(L["t"])] > 0.99
    err_r = np.linalg.norm(L["wrist_r"][:, :3] - L["target_r"][:, :3], axis=1)
    sm = dict(clip=clip, steps=len(L["t"]), sim_seconds=float(L["t"][-1]), wall_seconds=round(time.time() - t0, 1),
              right_wrist_track_err_mean=float(err_r[vr].mean()) if vr.any() else None,
              right_wrist_track_err_p95=float(np.percentile(err_r[vr], 95)) if vr.any() else None,
              mug_final=L["mug"][-1, :3].round(3).tolist(), saucer=sauc.round(3).tolist(),
              mug_on_saucer_final_xy=float(np.linalg.norm(L["mug"][-1, :2] - sauc[:2])), **sim)
    os.makedirs(args.out_dir, exist_ok=True)
    np.savez_compressed(f"{args.out_dir}/{clip}_g1_replay_{args.grasp}.npz", joint_names=np.array(robot.joint_names),
                        summary=json.dumps(sm), **L)
    if args.record and frames:
        import imageio
        imageio.mimsave(f"{args.out_dir}/{clip}_g1_{args.grasp}.mp4", frames, fps=50, quality=8)
    print("[replay]", json.dumps(sm), flush=True)
    return sm


paths = sorted(glob.glob(f"{args.traj_dir}/*_g1.npz"))
if args.episodes:
    paths = [p for p in paths if any(os.path.basename(p).startswith(e) for e in args.episodes)]
print("[replay] episodes:", [os.path.basename(p) for p in paths], flush=True)
results = []
for p in paths:
    if not app.is_running():
        break
    results.append(run_episode(p))
with open(f"{args.out_dir}/summary_{args.grasp}.json", "w") as f:
    json.dump(results, f, indent=1)
env.close()
app.close()
