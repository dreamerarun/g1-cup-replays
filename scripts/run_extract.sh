#!/bin/bash
# Runs perception on all 14 clips (inside vda-vision container). Skips clips already done.
cd /work
for v in videos720/IMG_*.avi; do
  c=$(basename $v .avi); [ -f out/perception/$c.npz ] && continue
  stride=1; python3 -I scripts/extract.py $v out/perception/$c.npz Ruicheng/moge-2-vitl-normal $stride 2>&1 | grep -E "s/frame|saved|Error|Traceback|File \"/work" 
done
echo ALL_DONE
