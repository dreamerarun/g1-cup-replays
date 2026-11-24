#!/bin/bash
# v5 perception for all clips: Metric Video Depth Anything (Large) + MediaPipe PnP hands (inside vda-vision:vda).
cd /work; mkdir -p out/perception_vda
for c in ${CLIPS:-$(ls videos720 | sed 's/.avi//')}; do
  [ -f out/perception_vda/$c.npz ] && [ -z "$FORCE" ] && continue
  python3 scripts/extract_vda.py videos720/$c.avi out/perception/$c.npz out/perception_vda/$c.npz 2>&1 | grep -E "VDA|saved|Error|Traceback|File \"/work"
done
echo VDA_ALL_DONE
