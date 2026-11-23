"""Camera tracking for one clip with VGGT (Wang et al., CVPR 2025): all keyframes are processed jointly in one
feed-forward pass, so every camera pose lives in ONE consistent world frame (no frame-to-frame drift).

Keyframes: every `stride`-th frame of the 720p clip (default 3 -> 10 fps), resized to 518x294.
Optional hand masking (--mask): the hands are the only moving things besides the mug; their pixels are greyed
out so the model anchors on the static table/wall/saucer.

Output <out>.npz:
  idx (N,)            keyframe indices into the 30 fps clip
  extrinsic (N,3,4)   world->camera (OpenCV), world = first keyframe's camera (VGGT units, arbitrary scale)
  intrinsic (N,3,3)   at 518x294
  depth (N,90,160)    VGGT depth on the same grid as extract.py's stride-8 coarse point map
  depth_conf (N,90,160)
Usage: python3 cam_track.py <video720.avi> <perception.npz> <out.npz> [--stride 3] [--mask]
"""
import argparse, time
import numpy as np, cv2, torch
import torch.nn.functional as F
from vggt.models.vggt import VGGT
from vggt.utils.pose_enc import pose_encoding_to_extri_intri

ap = argparse.ArgumentParser()
ap.add_argument("video"); ap.add_argument("perc"); ap.add_argument("out")
ap.add_argument("--stride", type=int, default=3)
ap.add_argument("--max-frames", type=int, default=170)
ap.add_argument("--mask", action="store_true")
a = ap.parse_args()

P = np.load(a.perc)
pres, uv = P["hand_present"], P["hand_uv"]
cap = cv2.VideoCapture(a.video)
frames = []
i = 0
while True:
    ok, f = cap.read()
    if not ok:
        break
    frames.append(f) if i % a.stride == 0 else None
    i += 1
idx = np.arange(0, i, a.stride)[:len(frames)]
if len(idx) > a.max_frames:                       # keep memory bounded: thin out evenly
    keep = np.linspace(0, len(idx) - 1, a.max_frames).round().astype(int)
    idx = idx[keep]; frames = [frames[k] for k in keep]
H0, W0 = frames[0].shape[:2]
W, H = 518, 294
imgs = []
for k, f in zip(idx, frames):
    if a.mask and k < len(pres):
        m = np.zeros((H0, W0), np.uint8)
        for h in range(2):
            if pres[k, h] and np.isfinite(uv[k, h]).all():
                cv2.fillConvexPoly(m, cv2.convexHull(uv[k, h].astype(np.int32)), 255)
        m = cv2.dilate(m, np.ones((41, 41), np.uint8))
        f = f.copy(); f[m > 0] = 127
    imgs.append(cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), (W, H), interpolation=cv2.INTER_AREA))
x = torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).float().div(255).cuda()

model = VGGT.from_pretrained("facebook/VGGT-1B").cuda().eval()
t0 = time.time()
with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    tok, ps_idx = model.aggregator(x[None])
with torch.no_grad():
    pose_enc = model.camera_head(tok)[-1]
    ext, intr = pose_encoding_to_extri_intri(pose_enc, (H, W))
    depth, conf = model.depth_head(tok, images=x[None], patch_start_idx=ps_idx)
dt = time.time() - t0
d = depth[0, ..., 0][:, None].float(); c = conf[0][:, None].float()
d = F.interpolate(d, size=(90, 160), mode="bilinear", align_corners=False)[:, 0]
c = F.interpolate(c, size=(90, 160), mode="bilinear", align_corners=False)[:, 0]
np.savez_compressed(a.out, idx=idx, extrinsic=ext[0].float().cpu().numpy(), intrinsic=intr[0].float().cpu().numpy(),
                    depth=d.cpu().numpy().astype(np.float32), depth_conf=c.cpu().numpy().astype(np.float32), size=(W, H))
cen = np.array([-R.T @ tt for R, tt in zip(ext[0, :, :, :3].float().cpu().numpy(), ext[0, :, :, 3].float().cpu().numpy())])
print(a.out, f"{len(idx)} keyframes in {dt:.1f}s, peak mem {torch.cuda.max_memory_allocated() / 1e9:.1f} GB, "
      f"camera path extent {np.ptp(cen, 0).round(3).tolist()}", flush=True)
