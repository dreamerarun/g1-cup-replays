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
TABLE_POS = (0.05, 0.67)   # table centre (x, y): 1.2 m across the robot, 0.9 m deep -> near edge at y = 0.22 (knee clearance)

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
fid = {k: robot.body_names.index(f"right_hand_{k}_link") for k in ("thumb_2", "index_1", "middle_1")}
MUG_R = 0.034                                   # robot-scale mug radius (6.8 cm mug, see build_assets.py)


def grasp_centre():
    """Mug axis for a Dex3 grasp: midpoint of the thumb tip and the index/middle tips (the pinch axis), kept
    clear of the palm by the mug radius + 1.5 cm so the mug sits between the fingers, not inside the hand."""
    th = pose_w(fid["thumb_2"])[:3]; fi = 0.5 * (pose_w(fid["index_1"])[:3] + pose_w(fid["middle_1"])[:3])
    c = 0.5 * (th + fi); pm = pose_w(bid["palm"])[:3]
    d = c[:2] - pm[:2]; n = np.linalg.norm(d)
    if n < MUG_R + 0.015:
        c[:2] = pm[:2] + d / max(n, 1e-6) * (MUG_R + 0.015)
    return c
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
    shift = np.array([dxy[0], dxy[1], args.table_z - meta["table_top_z"]])
    J = {s: D[f"joints_{s}"].copy() for s in ("left", "right")}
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
        set_pose(mug, [mug_xy[0], mug_xy[1], args.table_z + 0.012], q_mug)
        rest = {s: pose_w(bid[f"{s}_wrist_yaw_link"]) for s in ("left", "right")}
        ra = torch.tensor(np.r_[rest["left"], rest["right"], np.zeros(len(hand_names))], dtype=torch.float32, device=dev)
        for _ in range(25):
            env.step(ra[None])
        return {s: pose_w(bid[f"{s}_wrist_yaw_link"]) for s in ("left", "right")}

    # Dry run (no rendering) to fit the replay to the ROBOT's hand rather than the human's:
    #  1) at grasp_t, grasp centre = mean of palm + thumb/index/middle fingertip links -> seat the mug there;
    #  2) carry that virtual mug with the palm until release_t -> landing error vs. saucer centre;
    #  3) warp the right-hand targets smoothly over the carry (and fade out after) to cancel that error.
    if g_t is not None and r_t is not None:           # both modes: seat the mug in the robot's grip + land it
        ig, ir = int(np.searchsorted(T, g_t)), int(np.searchsorted(T, r_t))
        ss = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))
        wcarry = np.where(T <= r_t, ss((T - g_t) / max(r_t - g_t, 1e-3)), 1 - ss((T - r_t) / 1.0))
        J_right0 = J["right"].copy(); warp = np.zeros(2); seated = False
        for it in range(4):                               # fixed-point iterations on the landing error
            J["right"] = J_right0.copy(); J["right"][..., :2] += wcarry[:, None, None] * warp
            rest = prepare([5.0, 5.0])                    # real mug parked out of the way
            off_v = None
            for i in range(min(ir + 1, N)):
                env.step(action(i, rest)[None])
                if i == ig:
                    if os.environ.get("MUG_DEBUG") and not seated:
                        nm = {n: pose_w(robot.body_names.index(n))[:3] for n in robot.body_names if n.startswith("right_hand_")}
                        print("[graspdbg]", {k.replace("right_hand_", ""): v.round(3).tolist() for k, v in nm.items()})
                        th = [v for k, v in nm.items() if "thumb_2" in k][0]
                        for k, v in nm.items():
                            if k.endswith(("index_1_link", "middle_1_link", "palm_link")):
                                print("[graspdbg] thumb_tip ->", k, round(float(np.linalg.norm(v - th)), 3))
                    if not seated:                        # warp is 0 at grasp_t, so the seat is fixed after iter 0
                        gc = grasp_centre()
                        sim["mug_seat_shift_xy"] = float(np.linalg.norm(gc[:2] - mug0[:2]))
                        sim["grasp_centre_height"] = float(gc[2] - args.table_z)
                        mug0[:2] = gc[:2]; seated = True
                    off_v = torch.linalg.inv(mat(pose_w(bid["palm"]))) @ mat(np.r_[mug0[0], mug0[1], args.table_z + 0.012, q_mug])
            if off_v is None:
                break
            land = mu.unmake_pose(mat(pose_w(bid["palm"])) @ off_v)[0][0].numpy()
            err = sauc[:2] - land[:2]
            sim[f"landing_err_iter{it}"] = float(np.linalg.norm(err))
            if np.linalg.norm(err) < 0.015 or it == 3:
                break
            warp = warp + err
        sim["carry_warp_xy"] = float(np.linalg.norm(warp))

    rest = prepare(mug0)
    frames, log = [], {k: [] for k in ("t", "q", "target_l", "target_r", "wrist_l", "wrist_r", "palm", "mug")}
    attached, released, off = False, False, None
    t0 = time.time()
    for i in range(N):
        a = action(i, rest)
        env.step(a[None])
        palm = pose_w(bid["palm"])
        if args.grasp == "attach" and g_t is not None:
            if not attached and not released and T[i] >= g_t:
                mp = obj_pose(mug)
                off = torch.linalg.inv(mat(palm)) @ mat(mp); attached = True
                gc = grasp_centre()
                sim["grasp_centre_to_mug_xy_at_grasp"] = float(np.linalg.norm(gc[:2] - mp[:2]))
            if attached and r_t is not None and T[i] >= r_t:
                mp = obj_pose(mug); yaw_now = 2 * np.arctan2(mp[6], mp[3])
                set_pose(mug, [mp[0], mp[1], args.table_z + 0.012], [np.cos(yaw_now / 2), 0, 0, np.sin(yaw_now / 2)])
                attached, released = False, True
                sim["mug_to_saucer_xy_at_release"] = float(np.linalg.norm(mp[:2] - sauc[:2]))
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
            ego = env.scene["ego_cam"].data.output["rgb"][0, ..., :3].cpu().numpy()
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
