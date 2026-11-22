# G1 Cup Replays

Fourteen recordings of a person picking up a mug and placing it on a red saucer, converted into Unitree G1 humanoid motion in **Isaac Sim 5.1 / Isaac Lab 2.3**, with NVIDIA SimReady assets.

**Offline viewer:** download [g1-cup-replays.html](g1-cup-replays.html) (all videos embedded, 18 MB) and open it in any browser. You can send it to anyone.

Each video shows three synced views: **the source recording · the G1 in Isaac Sim (outside view) · the G1's head camera**.

| Episodes placed | Median wrist tracking error | Median mug offset from saucer centre |
|---|---|---|
| **13 / 14** | **5.4 mm** | **0.1 cm** |

## Results

| Episode | Length s | Grasp s | Set-down s | Wrist err mm (mean / p95) | Mug → saucer cm | Drift fix cm | Result |
|---|---:|---:|---:|---:|---:|---:|---|
| [IMG_0832](videos/IMG_0832_compare.mp4) | 10.1 | 4.77 | 7.87 | 2.9 / 7.0 | 0.1 | 8.4 | ✅ placed |
| [IMG_0833](videos/IMG_0833_compare.mp4) | 8.0 | 3.17 | 6.38 | 2.9 / 5.1 | 0.3 | 10.8 | ✅ placed |
| [IMG_0834](videos/IMG_0834_compare.mp4) | 10.9 | 5.89 | 8.76 | 37.5 / 73.3 | 0.4 | 14.2 | ⚠️ placed, reach-limited |
| [IMG_0835](videos/IMG_0835_compare.mp4) | 7.2 | 2.67 | 6.24 | 5.3 / 13.8 | 1.2 | 12.1 | ✅ placed |
| [IMG_0836](videos/IMG_0836_compare.mp4) | 7.1 | 2.57 | 4.14 | 2.5 / 6.3 | 0.1 | 10.3 | ✅ placed |
| [IMG_0837](videos/IMG_0837_compare.mp4) | 6.2 | 2.37 | 4.77 | 6.4 / 17.0 | 0.1 | 6.4 | ✅ placed |
| [IMG_0838](videos/IMG_0838_compare.mp4) | 12.5 | 3.07 | 6.74 | 8.7 / 24.2 | 1.0 | 9.8 | ✅ placed |
| [IMG_0839](videos/IMG_0839_compare.mp4) | 8.7 | 3.57 | 5.84 | 5.4 / 19.5 | 0.1 | 9.9 | ✅ placed |
| [IMG_0840](videos/IMG_0840_compare.mp4) | 10.6 | 3.07 | 6.57 | 348.8 / 813.7 | 17.5 | 56.2 | ❌ failed |
| [IMG_0841](videos/IMG_0841_compare.mp4) | 11.5 | 3.71 | 7.02 | 6.8 / 20.7 | 0.1 | 5.1 | ✅ placed |
| [IMG_0842](videos/IMG_0842_compare.mp4) | 9.5 | 2.94 | 5.80 | 4.7 / 17.7 | 0.1 | 10.0 | ✅ placed |
| [IMG_0843](videos/IMG_0843_compare.mp4) | 9.0 | 2.60 | 5.27 | 5.0 / 17.2 | 0.1 | 9.6 | ✅ placed |
| [IMG_0844](videos/IMG_0844_compare.mp4) | 9.8 | 4.17 | 7.10 | 10.6 / 90.4 | 0.1 | 9.5 | ✅ placed |
| [IMG_0846](videos/IMG_0846_compare.mp4) | 15.4 | 5.88 | 6.99 | 20.0 / 102.6 | 1.8 | 8.3 | ⚠️ placed, reach-limited |

*Drift fix* is how far the carry was nudged so the mug lands on the saucer, which corrects perception drift caused by head movement.

## Episodes

### IMG_0832 · ✅ placed

![IMG_0832](previews/IMG_0832.gif)

[Full-quality MP4](videos/IMG_0832_compare.mp4) · grasp 4.77 s · set down 7.87 s · mug 0.1 cm from saucer centre

### IMG_0833 · ✅ placed

![IMG_0833](previews/IMG_0833.gif)

[Full-quality MP4](videos/IMG_0833_compare.mp4) · grasp 3.17 s · set down 6.38 s · mug 0.3 cm from saucer centre

### IMG_0834 · ⚠️ placed, reach-limited

![IMG_0834](previews/IMG_0834.gif)

[Full-quality MP4](videos/IMG_0834_compare.mp4) · grasp 5.89 s · set down 8.76 s · mug 0.4 cm from saucer centre

### IMG_0835 · ✅ placed

![IMG_0835](previews/IMG_0835.gif)

[Full-quality MP4](videos/IMG_0835_compare.mp4) · grasp 2.67 s · set down 6.24 s · mug 1.2 cm from saucer centre

### IMG_0836 · ✅ placed

![IMG_0836](previews/IMG_0836.gif)

[Full-quality MP4](videos/IMG_0836_compare.mp4) · grasp 2.57 s · set down 4.14 s · mug 0.1 cm from saucer centre

### IMG_0837 · ✅ placed

![IMG_0837](previews/IMG_0837.gif)

[Full-quality MP4](videos/IMG_0837_compare.mp4) · grasp 2.37 s · set down 4.77 s · mug 0.1 cm from saucer centre

### IMG_0838 · ✅ placed

![IMG_0838](previews/IMG_0838.gif)

[Full-quality MP4](videos/IMG_0838_compare.mp4) · grasp 3.07 s · set down 6.74 s · mug 1.0 cm from saucer centre

### IMG_0839 · ✅ placed

![IMG_0839](previews/IMG_0839.gif)

[Full-quality MP4](videos/IMG_0839_compare.mp4) · grasp 3.57 s · set down 5.84 s · mug 0.1 cm from saucer centre

### IMG_0840 · ❌ failed

![IMG_0840](previews/IMG_0840.gif)

[Full-quality MP4](videos/IMG_0840_compare.mp4) · grasp 3.07 s · set down 6.57 s · mug 17.5 cm from saucer centre

### IMG_0841 · ✅ placed

![IMG_0841](previews/IMG_0841.gif)

[Full-quality MP4](videos/IMG_0841_compare.mp4) · grasp 3.71 s · set down 7.02 s · mug 0.1 cm from saucer centre

### IMG_0842 · ✅ placed

![IMG_0842](previews/IMG_0842.gif)

[Full-quality MP4](videos/IMG_0842_compare.mp4) · grasp 2.94 s · set down 5.80 s · mug 0.1 cm from saucer centre

### IMG_0843 · ✅ placed

![IMG_0843](previews/IMG_0843.gif)

[Full-quality MP4](videos/IMG_0843_compare.mp4) · grasp 2.60 s · set down 5.27 s · mug 0.1 cm from saucer centre

### IMG_0844 · ✅ placed

![IMG_0844](previews/IMG_0844.gif)

[Full-quality MP4](videos/IMG_0844_compare.mp4) · grasp 4.17 s · set down 7.10 s · mug 0.1 cm from saucer centre

### IMG_0846 · ⚠️ placed, reach-limited

![IMG_0846](previews/IMG_0846.gif)

[Full-quality MP4](videos/IMG_0846_compare.mp4) · grasp 5.88 s · set down 6.99 s · mug 1.8 cm from saucer centre

## How it works

**Perception** (on a Jetson AGX Orin, `docker/Dockerfile`, `scripts/extract.py`, `scripts/postprocess.py`)
1. MediaPipe Hand Landmarker gives the 21 joints of each hand. MoGe-2 gives metric depth, camera intrinsics, the table plane and the wall.
2. The red saucer anchors a table frame (origin at the saucer, z up, x toward the wall), so head motion is removed. One depth scale is set per clip from the saucer's unoccluded size.
3. The mug is found as a compact object standing on the table in the first frames. The grasp is the closest fingertip contact before lift-off; the set-down is the lowest palm point over the saucer.

**Retargeting** (`scripts/make_robot_traj.py`)
4. Hands and objects are mapped to the robot with one similarity transform (0.66× = G1 arm / human arm), keeping every hand–object relation. The output is 50 Hz OpenXR-style 26-joint hand poses.

**Simulation** (on the laptop, `scripts/replay_g1.py`)
5. Isaac Lab's fixed-base G1 upper-body env: Pink IK for both arms and waist, dex-retargeting for the Dex3 three-finger hands (`G1TriHandUpperBodyRetargeter`).
6. A dry run finds where the robot's grip closes and seats the mug there. A short fixed-point loop then warps the carry so the mug lands on the saucer.
7. Scene: SimReady `oaktablesmall` table and `plate_small` (recoloured red) as the saucer, Isaac `SM_Mug_B1` mug. Wrapper USDs with colliders and mass are in `assets/`, built by `scripts/build_assets.py`.

## Limitations

- **The mug is scripted while it's in the hand** (attach mode). With pure physics (`--grasp physics`) the open-loop Dex3 fingers knock the mug over. A learned grasp policy is the next step, and these replays can be its demonstrations.
- **IMG_0840 fails.** The head moved about 25 cm while the saucer was hidden under the hand, so the table frame drifted. Fixing it needs visual odometry.
- Legs and pelvis are fixed, since the clips show only hands.
- The source clips are first-person and hands-only (a neck-mounted phone). Two non-task clips (IMG_1490/1491) were excluded.

## Data

- `data/robot_replays/IMG_*_g1_replay_attach.npz` — the simulated robot per 50 Hz step: `q` (joint positions, names in `joint_names`), wrist targets and actual poses, palm and mug poses.
- `data/robot_targets/IMG_*_g1.npz` — retargeted OpenXR hand joints (world frame) plus metadata (grasp/release times, object placement).
- `results/summary_attach.json` — full simulation metrics; `results/events.jpg` — source frames at each detected grasp and set-down.

## Run

```bash
# replay one episode with the Isaac Sim GUI
cd ~/IsaacLab
./isaaclab.sh -p scripts/replay_g1.py --traj_dir data/robot_targets --episodes IMG_0832
# headless, record videos for all episodes
./isaaclab.sh -p scripts/replay_g1.py --traj_dir data/robot_targets --headless --record
```

`replay_g1.py` reads the asset wrappers from `/mnt/ntfsdata/vda_humanoid/assets`; change `ASSETS` at the top if you move them. It needs `qpsolvers==4.4.0` in Isaac Sim's Python (newer versions break Pink IK with daqp 0.7.2).
