# G1 Cup Replays

Fourteen recordings of a person picking up a mug and placing it on a red saucer, converted into Unitree G1 humanoid motion in **Isaac Sim 5.1 / Isaac Lab 2.3**, with NVIDIA SimReady assets.

**Offline viewer:** download [g1-cup-replays.html](g1-cup-replays.html) (all videos embedded, 13 MB) and open it in any browser. You can send it to anyone.

Each video shows three synced views: **the source recording · the G1 in Isaac Sim (outside view) · the G1's head camera**.

| Mug on the saucer (< 3 cm) | Median wrist tracking error | Median mug offset from saucer centre | Median drift fix |
|---|---|---|---|
| **14 / 14** | **2.4 mm** | **0.4 cm** | **4.5 cm** (v2: 10.0 cm) |

## Results

| Episode | Length s | Grasp s | Set-down s | Wrist err mm (mean / p95) | Mug → saucer cm | Drift fix cm (v2) | Result |
|---|---:|---:|---:|---:|---:|---:|---|
| [IMG_0832](videos/IMG_0832_compare.mp4) | 10.1 | 4.94 | 8.34 | 1.7 / 2.5 | 0.1 | 6.0 (8.3) | ✅ placed |
| [IMG_0833](videos/IMG_0833_compare.mp4) | 8.0 | 3.17 | 6.42 | 1.6 / 1.8 | 0.3 | 3.5 (7.9) | ✅ placed |
| [IMG_0834](videos/IMG_0834_compare.mp4) | 10.9 | 5.28 | 9.52 | 16.9 / 36.3 | 0.6 | 11.3 (13.7) | ⚠️ placed, reach-limited |
| [IMG_0835](videos/IMG_0835_compare.mp4) | 7.2 | 2.90 | 6.30 | 2.4 / 5.8 | 0.9 | 22.0 (10.1) | ✅ placed |
| [IMG_0836](videos/IMG_0836_compare.mp4) | 7.1 | 2.63 | 4.87 | 1.7 / 3.2 | 0.9 | 3.7 (10.2) | ✅ placed |
| [IMG_0837](videos/IMG_0837_compare.mp4) | 6.2 | 2.23 | 4.77 | 2.3 / 4.1 | 0.0 | 5.6 (8.9) | ✅ placed |
| [IMG_0838](videos/IMG_0838_compare.mp4) | 12.5 | 3.28 | 6.74 | 2.2 / 7.2 | 0.2 | 3.2 (11.2) | ✅ placed |
| [IMG_0839](videos/IMG_0839_compare.mp4) | 8.7 | 3.43 | 6.87 | 2.3 / 2.4 | 0.7 | 2.8 (8.8) | ✅ placed |
| [IMG_0840](videos/IMG_0840_compare.mp4) | 10.6 | 3.37 | 7.30 | 2.3 / 5.1 | 0.4 | 5.0 (12.5) | ✅ placed |
| [IMG_0841](videos/IMG_0841_compare.mp4) | 11.5 | 3.74 | 7.06 | 3.3 / 17.7 | 0.4 | 2.8 (10.9) | ✅ placed |
| [IMG_0842](videos/IMG_0842_compare.mp4) | 9.5 | 3.26 | 6.13 | 2.7 / 11.0 | 0.4 | 4.5 (9.1) | ✅ placed |
| [IMG_0843](videos/IMG_0843_compare.mp4) | 9.0 | 2.73 | 5.30 | 4.3 / 14.8 | 0.1 | 3.5 (9.5) | ✅ placed |
| [IMG_0844](videos/IMG_0844_compare.mp4) | 9.8 | 4.30 | 7.10 | 3.4 / 10.4 | 0.3 | 2.7 (9.7) | ✅ placed |
| [IMG_0846](videos/IMG_0846_compare.mp4) | 15.4 | 5.59 | 9.03 | 2.7 / 7.6 | 0.3 | 6.5 (10.0) | ✅ placed |

*Drift fix* is how far the carry was nudged so the mug lands on the saucer. It absorbs what perception gets wrong about where your hand is relative to the table; camera tracking cut it from 10 cm to about 4.5 cm.

## Episodes

### IMG_0832 · ✅ placed

![IMG_0832](previews/IMG_0832.gif)

[Full-quality MP4](videos/IMG_0832_compare.mp4) · grasp 4.94 s · set down 8.34 s · mug 0.1 cm from saucer centre

### IMG_0833 · ✅ placed

![IMG_0833](previews/IMG_0833.gif)

[Full-quality MP4](videos/IMG_0833_compare.mp4) · grasp 3.17 s · set down 6.42 s · mug 0.3 cm from saucer centre

### IMG_0834 · ⚠️ placed, reach-limited

![IMG_0834](previews/IMG_0834.gif)

[Full-quality MP4](videos/IMG_0834_compare.mp4) · grasp 5.28 s · set down 9.52 s · mug 0.6 cm from saucer centre

### IMG_0835 · ✅ placed

![IMG_0835](previews/IMG_0835.gif)

[Full-quality MP4](videos/IMG_0835_compare.mp4) · grasp 2.90 s · set down 6.30 s · mug 0.9 cm from saucer centre

### IMG_0836 · ✅ placed

![IMG_0836](previews/IMG_0836.gif)

[Full-quality MP4](videos/IMG_0836_compare.mp4) · grasp 2.63 s · set down 4.87 s · mug 0.9 cm from saucer centre

### IMG_0837 · ✅ placed

![IMG_0837](previews/IMG_0837.gif)

[Full-quality MP4](videos/IMG_0837_compare.mp4) · grasp 2.23 s · set down 4.77 s · mug 0.0 cm from saucer centre

### IMG_0838 · ✅ placed

![IMG_0838](previews/IMG_0838.gif)

[Full-quality MP4](videos/IMG_0838_compare.mp4) · grasp 3.28 s · set down 6.74 s · mug 0.2 cm from saucer centre

### IMG_0839 · ✅ placed

![IMG_0839](previews/IMG_0839.gif)

[Full-quality MP4](videos/IMG_0839_compare.mp4) · grasp 3.43 s · set down 6.87 s · mug 0.7 cm from saucer centre

### IMG_0840 · ✅ placed

![IMG_0840](previews/IMG_0840.gif)

[Full-quality MP4](videos/IMG_0840_compare.mp4) · grasp 3.37 s · set down 7.30 s · mug 0.4 cm from saucer centre

### IMG_0841 · ✅ placed

![IMG_0841](previews/IMG_0841.gif)

[Full-quality MP4](videos/IMG_0841_compare.mp4) · grasp 3.74 s · set down 7.06 s · mug 0.4 cm from saucer centre

### IMG_0842 · ✅ placed

![IMG_0842](previews/IMG_0842.gif)

[Full-quality MP4](videos/IMG_0842_compare.mp4) · grasp 3.26 s · set down 6.13 s · mug 0.4 cm from saucer centre

### IMG_0843 · ✅ placed

![IMG_0843](previews/IMG_0843.gif)

[Full-quality MP4](videos/IMG_0843_compare.mp4) · grasp 2.73 s · set down 5.30 s · mug 0.1 cm from saucer centre

### IMG_0844 · ✅ placed

![IMG_0844](previews/IMG_0844.gif)

[Full-quality MP4](videos/IMG_0844_compare.mp4) · grasp 4.30 s · set down 7.10 s · mug 0.3 cm from saucer centre

### IMG_0846 · ✅ placed

![IMG_0846](previews/IMG_0846.gif)

[Full-quality MP4](videos/IMG_0846_compare.mp4) · grasp 5.59 s · set down 9.03 s · mug 0.3 cm from saucer centre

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
7. **Grip that follows your hand:** the robot keeps your wrist angle and closes around the mug where it stood in the video. The mug's axis goes through the Dex3 hand's grip pocket (one mug radius out from the palm, just past the thumb base; palm on the rim when it faces down), and the thumb, index and middle fingers each close (bisection on the Dex3 collision meshes) until they touch it. A fixed-point loop then warps the carry in 3-D so the mug lands centred on the saucer and standing on it; the mug straightens over the last 0.5 s so it is set down upright.
   The mug is real size (8.5 cm), not scaled with the arm, because the Dex3 hand is about human-sized.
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

## Version 3: camera tracking and grip

- **Drift:** VGGT camera tracking replaces anchor interpolation. The mug resting on the saucer at the end of each clip now sits a median 3.4 cm from the saucer centre in perception (was 5.9 cm, and 55 cm in IMG_0840); the carry correction in simulation dropped from a median 10 cm to 4 cm.
- **Grip:** the robot's wrist already followed your wrist angle to about 1°. The visible mismatch was straight Dex3 fingers and a generic mug seat. The hand now approaches from your side (median 5° off your direction), touches the mug, and the fingers wrap it.
- **Table:** moved 8 cm toward the robot; in v2 several mugs started just past the table's near edge.

## Limitations

- **The mug is scripted while it's in the hand** (attach mode). With pure physics (`--grasp physics`) the open-loop Dex3 fingers knock the mug over. A learned grasp policy is the next step, and these replays can be its demonstrations.
- A carry correction of a few cm remains: monocular hand depth near the camera is only good to a few cm. IMG_0835's saucer is near the edge of the G1's reach and needs 22 cm.
- IMG_0834 asks for a wrist twist beyond the G1's joint limits, so its hand lags the target.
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
