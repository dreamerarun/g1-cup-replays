#!/bin/bash
# Online / streaming Video Depth Anything (metric, Large) + MediaPipe for all clips (inside vda-vision:vda).
cd /work; mkdir -p out/perception_ovda
for c in ${CLIPS:-$(ls videos720 | sed 's/.avi//')}; do
  [ -f out/perception_ovda/$c.npz ] && [ -z "$FORCE" ] && continue
  VDA_STREAM=1 python3 scripts/extract_vda.py videos720/$c.avi out/perception/$c.npz out/perception_ovda/$c.npz 2>&1 | grep -E "VDA|saved|Error|Traceback|File \"/work"
done
echo OVDA_ALL_DONE
