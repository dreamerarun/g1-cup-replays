#!/bin/bash
# End-to-end finish: post-process all clips -> copy to laptop -> replay in Isaac Sim -> comparison videos.
set -e
cd ~/vda_humanoid
L=${LAPTOP:?set LAPTOP=user@host of the Isaac Sim machine}; R=${REMOTE_DIR:-/mnt/ntfsdata/vda_humanoid}
echo "== post-processing"
docker run --rm --user $(id -u):$(id -g) -e MPLCONFIGDIR=/tmp -e CAM=${CAM:-cam} -v ~/vda_humanoid:/work vda-vision:cam bash -c "bash scripts/run_post.sh 2>&1 | grep -v Warn; python3 -I scripts/event_sheet.py 2>/dev/null"
echo "== copy to laptop"
scp -q out/g1/*_g1.npz $L:$R/g1_traj/
scp -q scripts/*.py scripts/*.sh $L:$R/scripts/
echo "== Isaac Sim replay (all episodes)"
ssh $L "cd ~/IsaacLab && timeout 14000 ./isaaclab.sh -p $R/scripts/replay_g1.py --headless --record > $R/replays/final.log 2>&1; grep -E '\[replay\] \{|Traceback' $R/replays/final.log | cut -c1-120"
echo "== comparison videos"
mkdir -p out/videos out/sim
scp -q "$L:$R/replays/*_g1_attach.mp4" "$L:$R/replays/summary_attach.json" out/sim/
for f in out/perception/*.npz; do
  c=$(basename $f .npz)
  ev=$(python3 -c "import json;s=json.load(open('out/traj/${c}_summary.json'));print(s.get('grasp_t',''),s.get('release_t',''))")
  docker run --rm --user $(id -u):$(id -g) -v ~/vda_humanoid:/work vda-vision:cam python3 -I scripts/compose_compare.py videos720/$c.avi out/sim/${c}_g1_attach.mp4 out/videos/${c}_compare.mp4 $ev 2>&1 | tail -1
done
scp -q out/videos/*_compare.mp4 $L:$R/replays/
echo FINALIZE_DONE
