#!/bin/bash
# VGGT camera tracking for every clip (inside vda-vision:cam, /work = ~/vda_humanoid). Skips finished clips.
cd /work; mkdir -p out/cam out/cam_mask
for v in videos720/IMG_*.avi; do
  c=$(basename $v .avi); [ -f out/perception/$c.npz ] || continue
  [ -f out/cam/$c.npz ] || python3 -I scripts/cam_track.py $v out/perception/$c.npz out/cam/$c.npz 2>&1 | grep -E "keyframes|Error|Traceback"
  [ -f out/cam_mask/$c.npz ] || python3 -I scripts/cam_track.py $v out/perception/$c.npz out/cam_mask/$c.npz --mask 2>&1 | grep -E "keyframes|Error|Traceback"
done
echo ALL_DONE
