# G1 Cup Replays

Fourteen recordings of a person picking up a mug and placing it on a red saucer, converted into Unitree G1 humanoid motion in **Isaac Sim 5.1 / Isaac Lab 2.3**, with NVIDIA SimReady assets.

**Offline viewer:** download [g1-cup-replays.html](g1-cup-replays.html) (all videos embedded, 14 MB) and open it in any browser. You can send it to anyone.

Each video shows three synced views: **the source recording · the G1 in Isaac Sim (outside view) · the G1 filmed from your tracked head-camera position**, so the first and third panels line up.

| Mug on the saucer (< 3 cm) | Median mug offset from saucer centre | Median cup path vs yours (p90) | Closest hand–cup, all episodes |
|---|---|---|---|
| **14 / 14** | **0.1 cm** | **0.3 cm** | **-1.4 mm** |

## Results

| Episode | Length s | Grasp s | Set-down s | Wrist err mm (mean / p95) | Mug → saucer cm | Cup path vs yours cm (p90) | Closest hand–cup mm (reach / carry) | Fingers at grasp mm (max) | Result |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| [IMG_0832](videos/IMG_0832_compare.mp4) | 10.1 | 4.94 | 8.34 | 2.0 / 3.1 | 0.0 | 0.2 | 2.2 / 1.2 | 3.8 | ✅ placed |
| [IMG_0833](videos/IMG_0833_compare.mp4) | 8.0 | 3.17 | 6.42 | 1.5 / 2.4 | 0.1 | 0.2 | 0.6 / -0.6 | 3.3 | ✅ placed |
| [IMG_0834](videos/IMG_0834_compare.mp4) | 10.9 | 5.28 | 9.52 | 18.2 / 27.0 | 2.6 | 6.8 | 1.5 / 0.2 | 3.0 | ⚠️ placed, joint-limited |
| [IMG_0835](videos/IMG_0835_compare.mp4) | 7.2 | 2.90 | 6.30 | 1.4 / 2.2 | 0.6 | 1.4 | 0.9 / 0.6 | 3.6 | ✅ placed |
| [IMG_0836](videos/IMG_0836_compare.mp4) | 7.1 | 2.63 | 4.87 | 2.1 / 7.1 | 0.0 | 0.2 | 0.9 / 0.2 | 3.7 | ✅ placed |
| [IMG_0837](videos/IMG_0837_compare.mp4) | 6.2 | 2.23 | 4.77 | 1.3 / 2.2 | 0.1 | 0.5 | 1.5 / 0.2 | 3.5 | ✅ placed |
| [IMG_0838](videos/IMG_0838_compare.mp4) | 12.5 | 3.28 | 6.74 | 1.5 / 2.9 | 0.0 | 0.2 | 3.1 / 1.1 | 3.6 | ✅ placed |
| [IMG_0839](videos/IMG_0839_compare.mp4) | 8.7 | 3.43 | 6.87 | 1.6 / 2.0 | 0.1 | 0.3 | 3.0 / 1.6 | 3.3 | ✅ placed |
| [IMG_0840](videos/IMG_0840_compare.mp4) | 10.6 | 3.37 | 7.30 | 5.3 / 42.6 | 0.1 | 0.4 | 1.1 / -0.2 | 3.2 | ✅ placed |
| [IMG_0841](videos/IMG_0841_compare.mp4) | 11.5 | 3.74 | 7.06 | 1.5 / 2.2 | 0.0 | 0.3 | 2.7 / 0.8 | 3.6 | ✅ placed |
| [IMG_0842](videos/IMG_0842_compare.mp4) | 9.5 | 3.26 | 6.13 | 1.4 / 2.2 | 0.0 | 0.2 | -0.8 / -1.4 | 3.8 | ✅ placed |
| [IMG_0843](videos/IMG_0843_compare.mp4) | 9.0 | 2.73 | 5.30 | 2.6 / 10.7 | 0.0 | 0.2 | -1.2 / -1.1 | 3.9 | ✅ placed |
| [IMG_0844](videos/IMG_0844_compare.mp4) | 9.8 | 4.30 | 7.10 | 2.3 / 4.5 | 0.0 | 0.2 | -0.3 / 0.7 | 3.1 | ✅ placed |
| [IMG_0846](videos/IMG_0846_compare.mp4) | 15.4 | 5.59 | 9.03 | 1.6 / 2.9 | 0.5 | 1.0 | 2.6 / 1.1 | 3.2 | ✅ placed |

*Cup path vs yours* is the 90th-percentile distance, during the carry, between the robot's cup and your cup. *Closest hand–cup* is the smallest distance from any part of the robot hand's visible mesh to the cup's surface (closed over its opening); negative values are the surface brushed by about 1 mm.

## Episodes

### IMG_0832 · ✅ placed

![IMG_0832](previews/IMG_0832.gif)

[Full-quality MP4](videos/IMG_0832_compare.mp4) · grasp 4.94 s · set down 8.34 s · mug 0.0 cm from saucer centre · cup path within 0.2 cm of yours (p90) · closest hand–cup 2.2 mm reaching / 1.2 mm carrying

### IMG_0833 · ✅ placed

![IMG_0833](previews/IMG_0833.gif)

[Full-quality MP4](videos/IMG_0833_compare.mp4) · grasp 3.17 s · set down 6.42 s · mug 0.1 cm from saucer centre · cup path within 0.2 cm of yours (p90) · closest hand–cup 0.6 mm reaching / -0.6 mm carrying

### IMG_0834 · ⚠️ placed, joint-limited

![IMG_0834](previews/IMG_0834.gif)

[Full-quality MP4](videos/IMG_0834_compare.mp4) · grasp 5.28 s · set down 9.52 s · mug 2.6 cm from saucer centre · cup path within 6.8 cm of yours (p90) · closest hand–cup 1.5 mm reaching / 0.2 mm carrying

### IMG_0835 · ✅ placed

![IMG_0835](previews/IMG_0835.gif)

[Full-quality MP4](videos/IMG_0835_compare.mp4) · grasp 2.90 s · set down 6.30 s · mug 0.6 cm from saucer centre · cup path within 1.4 cm of yours (p90) · closest hand–cup 0.9 mm reaching / 0.6 mm carrying

### IMG_0836 · ✅ placed

![IMG_0836](previews/IMG_0836.gif)

[Full-quality MP4](videos/IMG_0836_compare.mp4) · grasp 2.63 s · set down 4.87 s · mug 0.0 cm from saucer centre · cup path within 0.2 cm of yours (p90) · closest hand–cup 0.9 mm reaching / 0.2 mm carrying

### IMG_0837 · ✅ placed

![IMG_0837](previews/IMG_0837.gif)

[Full-quality MP4](videos/IMG_0837_compare.mp4) · grasp 2.23 s · set down 4.77 s · mug 0.1 cm from saucer centre · cup path within 0.5 cm of yours (p90) · closest hand–cup 1.5 mm reaching / 0.2 mm carrying

### IMG_0838 · ✅ placed

![IMG_0838](previews/IMG_0838.gif)

[Full-quality MP4](videos/IMG_0838_compare.mp4) · grasp 3.28 s · set down 6.74 s · mug 0.0 cm from saucer centre · cup path within 0.2 cm of yours (p90) · closest hand–cup 3.1 mm reaching / 1.1 mm carrying

### IMG_0839 · ✅ placed

![IMG_0839](previews/IMG_0839.gif)

[Full-quality MP4](videos/IMG_0839_compare.mp4) · grasp 3.43 s · set down 6.87 s · mug 0.1 cm from saucer centre · cup path within 0.3 cm of yours (p90) · closest hand–cup 3.0 mm reaching / 1.6 mm carrying

### IMG_0840 · ✅ placed

![IMG_0840](previews/IMG_0840.gif)

[Full-quality MP4](videos/IMG_0840_compare.mp4) · grasp 3.37 s · set down 7.30 s · mug 0.1 cm from saucer centre · cup path within 0.4 cm of yours (p90) · closest hand–cup 1.1 mm reaching / -0.2 mm carrying

### IMG_0841 · ✅ placed

![IMG_0841](previews/IMG_0841.gif)

[Full-quality MP4](videos/IMG_0841_compare.mp4) · grasp 3.74 s · set down 7.06 s · mug 0.0 cm from saucer centre · cup path within 0.3 cm of yours (p90) · closest hand–cup 2.7 mm reaching / 0.8 mm carrying

### IMG_0842 · ✅ placed

![IMG_0842](previews/IMG_0842.gif)

[Full-quality MP4](videos/IMG_0842_compare.mp4) · grasp 3.26 s · set down 6.13 s · mug 0.0 cm from saucer centre · cup path within 0.2 cm of yours (p90) · closest hand–cup -0.8 mm reaching / -1.4 mm carrying

### IMG_0843 · ✅ placed

![IMG_0843](previews/IMG_0843.gif)

[Full-quality MP4](videos/IMG_0843_compare.mp4) · grasp 2.73 s · set down 5.30 s · mug 0.0 cm from saucer centre · cup path within 0.2 cm of yours (p90) · closest hand–cup -1.2 mm reaching / -1.1 mm carrying

### IMG_0844 · ✅ placed

![IMG_0844](previews/IMG_0844.gif)

[Full-quality MP4](videos/IMG_0844_compare.mp4) · grasp 4.30 s · set down 7.10 s · mug 0.0 cm from saucer centre · cup path within 0.2 cm of yours (p90) · closest hand–cup -0.3 mm reaching / 0.7 mm carrying

### IMG_0846 · ✅ placed

![IMG_0846](previews/IMG_0846.gif)

[Full-quality MP4](videos/IMG_0846_compare.mp4) · grasp 5.59 s · set down 9.03 s · mug 0.5 cm from saucer centre · cup path within 1.0 cm of yours (p90) · closest hand–cup 2.6 mm reaching / 1.1 mm carrying

## How it works

**Perception** (on a Jetson AGX Orin, `docker/Dockerfile`, `scripts/extract.py`, `scripts/postprocess.py`)
1. MediaPipe Hand Landmarker gives the 21 joints of each hand. MoGe-2 gives metric depth, camera intrinsics, the table plane and the wall.
2. **Camera tracking** (`scripts/cam_track.py`, `docker/Dockerfile.cam`): VGGT-1B estimates the head camera's pose for ~100 keyframes per clip jointly, in one feed-forward pass (≈45 s per clip on the Orin), so the camera path cannot drift. VGGT's scale is tied to metres by comparing its depth with the saucer-scaled MoGe depth; MoGe's per-frame scale wobble (~15%) is corrected the same way.
3. The table frame (origin at the saucer, z up, x toward the wall) is fixed once in that world, each axis averaged over every frame that sees the table plane, the wall or the saucer. In the tracked world the saucer stays put to ~1 cm.
4. The mug is found as a compact object standing on the table in the first frames. The grasp is the closest fingertip contact before lift-off; the set-down is the lowest palm point over the saucer. The carried mug moves rigidly with the hand (it turns 10–40° with your wrist during the carry).

**Retargeting** (`scripts/make_robot_traj.py`)
5. Hands and objects are mapped to the robot with one similarity transform (0.66× = G1 arm / human arm), keeping every hand–object relation. The output is 50 Hz OpenXR-style 26-joint hand poses.

**Simulation** (on the laptop, `scripts/replay_g1.py`)
6. Isaac Lab's fixed-base G1 upper-body env: Pink IK for both arms and waist, dex-retargeting for the Dex3 three-finger hands (`G1TriHandUpperBodyRetargeter`).
7. **Hand orientation:** the robot wrist follows your hand's turning (yaw about the vertical) frame by frame. While the cup is carried, the hand's tilt is held at its average over the carry (swing–twist decomposition, `make_robot_traj.py --carry-tilt cup`): your cup stays upright in a rigid grip, so your hand's tilt is constant, and from a top-down head camera the tilt is the poorly measured part (it drifted 11–39°).
   **Grasp:** the hand position (never its orientation) is searched so that, on the render meshes, the palm is 3 mm and each Dex3 finger 2.5 mm from the cup (cup closed over its opening, measured profile + handle), the open hand clears the cup and the whole hand stays ≥ 6 mm above the table. The hand opens as it leaves rest, slides straight in along the measured clearest direction, holds still 0.7 s, and the fingers close. The grip is locked once reached.
   **Never inside the cup:** the dry run measures hand–cup clearance over the whole approach and pushes the path outward along the cup surface where needed; after attach, any finger closer than 1.5 mm is reopened to 2.5 mm.
   **Cup follows your cup:** the robot hand is corrected frame by frame so its cup follows your cup's path and lands on the saucer when yours does; the best measured dry-run pass is replayed.
   **Your viewpoint:** the third panel is rendered from your tracked head-camera pose, mapped into the robot world.
8. Scene: SimReady `oaktablesmall` table and `plate_small` (recoloured red) as the saucer, Isaac `SM_Mug_B1` mug. Wrapper USDs with colliders and mass are in `assets/`, built by `scripts/build_assets.py`.

## Version 2 tuning

- **Torso:** waist yaw and roll are locked (`--waist pitch`); only forward lean is used. v1 let the IK twist and roll the torso 20–50°.
- **Wrist:** IK orientation weight 0.5 instead of 2.0 (`--orient_cost`), so hand position wins when your wrist twist exceeds the G1's limits. Wrist rotation is smoothed over 0.6 s; rest-pose transitions take 0.8 s.
- **Left arm** rests (`--left rest`) instead of copying the idle left hand.
- **Workspace:** table at 0.74 m, objects at most 0.32 m in front of the pelvis.

## Version 3: camera tracking and grip

- **Drift:** VGGT camera tracking replaces anchor interpolation. The mug resting on the saucer at the end of each clip now sits a median 3.4 cm from the saucer centre in perception (was 5.9 cm, and 55 cm in IMG_0840); the carry correction in simulation dropped from a median 10 cm to 4 cm.
- **Grip:** the robot's wrist already followed your wrist angle to about 1°. The visible mismatch was straight Dex3 fingers, a mug scaled too small for the robot hand, and a generic seat. The mug is now real size and sits in the hand's grip pocket with the fingers closed on it; at the grasp the palm is within a few mm of the mug, and the mug is set down standing on the saucer (within 1 cm).
- **Table:** moved 8 cm toward the robot; in v2 several mugs started just past the table's near edge.

## Version 4: side grip, cup path and your viewpoint

- **Grip:** v3.1 gripped the cup from the top, so fingers could dip into the opening, and the cup was straightened inside the hand. Now the cup is gripped from the side and stays rigid in the hand; the hand itself turns so the cup is upright at set-down.
- **Cup path:** v3 only fitted the moment of release, so in some clips the robot's cup hovered up to 19 cm away and swooped onto the saucer late. The robot's cup now follows your cup frame by frame (median 0.7 cm at p90) and reaches the saucer when yours does.
- **Arm:** each clip eases in from the rest pose (v3.1 snapped the arm at the first frame); a dry-run pass that diverges at joint limits is no longer used.
- **Third panel:** rendered from your head camera's position instead of the G1's head.

## Version 7: your hand orientation, no hand inside the cup

- **Orientation:** v4–v6 copied the measured hand tilt, which drifts 11–39° from a top-down camera; the robot carried the cup tipped up to 60° and rolled its wrist at set-down. Now the tilt is held while carrying (the cup is upright in your video), and the turning follows your hand. The side-grip tilt of v4 is gone.
- **Contact:** the hand used to cut through the cup during the last second of the reach (up to 35 mm) and some fingers closed on air (20–40 mm gaps). Now every episode stays ≤ 1.4 mm from the cup surface at worst, and fingers end 0.6–3.9 mm from it.
- **Depth models tested:** Metric Video Depth Anything Large, offline (`scripts/extract_vda.py`) and streaming/online (`VDA_STREAM=1`, `scripts/run_ovda.sh`), and MediaPipe PnP hand pose (`docker/Dockerfile.vda`). Cup-in-hand vs saucer at release, median over 14 clips: MoGe-2 3.2 cm, VDA offline 5.0 cm, VDA streaming 7.0 cm, with PnP 7.2–7.9 cm; none tracked the hand tilt better. MoGe-2 + VGGT + MediaPipe is kept.

## Limitations

- **The mug is scripted while it's in the hand** (attach mode). With pure physics (`--grasp physics`) the open-loop Dex3 fingers knock the mug over. A learned grasp policy is the next step, and these replays can be its demonstrations.
- In IMG_0834 you pick the cup up from its far side with your wrist turned; the G1's right arm cannot make that turn, its elbow swings up and its cup trails yours (6.8 cm p90, set down 2.6 cm off centre).
- The cup is real size while the scene is scaled 0.66×, so in the third panel it looks a bit larger than in your video.
- Legs and pelvis are fixed, since the clips show only hands.
- The source clips are first-person and hands-only (a neck-mounted phone). Two non-task clips (IMG_1490/1491) were excluded.

## Data

- `data/robot_replays/IMG_*_g1_replay_attach.npz` — the simulated robot per 50 Hz step: `q` (joint positions, names in `joint_names`), wrist targets and actual poses, palm and mug poses.
- `data/robot_targets/IMG_*_g1.npz` — retargeted OpenXR hand joints (world frame) plus metadata (grasp/release times, object placement).
- `results/summary_attach.json` — full simulation metrics; `results/events.jpg` — source frames at each detected grasp and set-down; `results/perception/*_summary.json` — per-clip perception metrics (camera tracking, drift check).

## Run

```bash
# replay one episode with the Isaac Sim GUI
cd ~/IsaacLab
./isaaclab.sh -p scripts/replay_g1.py --traj_dir data/robot_targets --episodes IMG_0832
# headless, record videos for all episodes
./isaaclab.sh -p scripts/replay_g1.py --traj_dir data/robot_targets --headless --record
```

`replay_g1.py` reads the asset wrappers from `/mnt/ntfsdata/vda_humanoid/assets`; change `ASSETS` at the top if you move them. It needs `qpsolvers==4.4.0` in Isaac Sim's Python (newer versions break Pink IK with daqp 0.7.2).

## v8 (work in progress, stopped): side grip and VDA comparison

**Why the robot held the cup from above:** the head camera looks down on the back of the hand, so the measured palm pointed 54–68° downward in every clip, and the robot copied that.

**Fix (`make_robot_traj.py --carry-tilt side`, now the default):** while the cup is held, the palm is stood upright (little-finger side down, palm facing the cup) with the smallest rotation that does it. The hand's heading around the cup still follows the video frame by frame. It eases in over 0.5 s before the grasp and out after the set-down.

**Status when stopped**

| Episode | Result |
|---|---|
| IMG_0832, IMG_0835 | Tested: hand is sideways on the cup during the carry, fingers 0.8–3 mm from the cup, closest hand–cup during reach and carry within −1.3 mm (light touch), mug placed (videos in `videos_side_test/`) |
| IMG_0843 | Tested after the finger pre-shape fix: reach −0.1 mm |
| IMG_0841 | The hand still entered the cup by about 35 mm on the way in. Cause found: on early dry-run passes the grasp pose is not settled yet, and the "push the hand out" correction learned from those contacts and pushed the hand the wrong way. Fix committed in `replay_g1.py` (learn the push only once the grasp residual is under 8 mm, cap 4 cm), **not yet verified**. |

The full 14-episode side-grip replays (MoGe-2 and VDA) were **not run**; `results/`, `videos/` and `data/robot_replays/` are still v7.

**In this commit**
- `data/robot_targets_side/`: side-grip robot targets, MoGe-2 depth.
- `data/robot_targets_vda_side/`: side-grip robot targets, VDA (offline, Kabsch) depth. IMG_0846 has no grasp/release detected with VDA.
- `scripts/replay_g1.py`: finger pre-shape (open only as wide as the cup allows), gated push field, `REACH_DEBUG=1` and `DRY_ITERS` env vars for debugging.
- `scripts/run_side.sh`: runs both full replays back to back (about 6 h each on an RTX 4050 laptop) and builds the comparison videos.
- `scripts/episodes_json.py`, `scripts/page_v8.py`, `scripts/page_v8_template.html`: build the page with the MoGe-vs-VDA comparison section at the end.

To resume: `LAPTOP=user@host bash scripts/run_side.sh`.

**Depth comparison so far (perception only)**

Median distance between the cup in hand and the saucer at release, and median drift of the resting cup:

| Depth model | Cup vs saucer at release | Resting-cup drift |
|---|---|---|
| MoGe-2 | 3.2 cm | 3.3 cm |
| VDA offline + Kabsch | 5.0 cm | 5.7 cm |
| VDA offline + PnP | 7.2 cm | 5.7 cm |
| VDA streaming + Kabsch | 7.0 cm | 5.8 cm |
| VDA streaming + PnP | 7.9 cm | 5.8 cm |
