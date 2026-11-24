#!/bin/bash
# Side-grip release: full Isaac Sim replays for both depth sources (MoGe-2, VDA), then side-by-side videos.
#   MoGe -> replays/ , VDA -> replays_vda/ on the Isaac machine; out/sim + out/videos and out/sim_vda + out/videos_vda here.
set -e
cd ~/vda_humanoid
L=${LAPTOP:?set LAPTOP=user@host of the Isaac Sim machine}; R=${REMOTE_DIR:-/mnt/ntfsdata/vda_humanoid}
ISAAC="cd ~/IsaacLab && timeout 30000 ./isaaclab.sh -p $R/scripts/replay_g1.py --headless --record"
kill_kit='for p in $(pgrep -f "kit|isaac|replay_g1"); do [ $p != $$ ] && kill -9 $p 2>/dev/null; done; true'
scp -q scripts/replay_g1.py $L:$R/scripts/
if [ -z "$SKIP_MOGE" ]; then
  echo "== MoGe side-grip replay"
  ssh $L "$kill_kit; [ -d $R/replays_v7 ] || mv $R/replays $R/replays_v7; mkdir -p $R/replays; $ISAAC --out_dir $R/replays > $R/replays/final.log 2>&1; grep -cE '\[replay\] \{' $R/replays/final.log"
fi
echo "== VDA side-grip replay"
VEPS=$(ls out/g1_vda/*_g1.npz | xargs -n1 basename | sed 's/_g1.npz//' | grep -v IMG_0846 | tr '\n' ' ')
ssh $L "$kill_kit; mkdir -p $R/replays_vda; $ISAAC --traj_dir $R/g1_traj_vda --out_dir $R/replays_vda --episodes $VEPS > $R/replays_vda/final.log 2>&1; grep -cE '\[replay\] \{' $R/replays_vda/final.log; $kill_kit"
echo "== comparison videos"
for v in "" _vda; do
  mkdir -p out/sim$v out/videos$v
  scp -q "$L:$R/replays$v/*_g1_attach.mp4" "$L:$R/replays$v/*_replay_attach.npz" "$L:$R/replays$v/summary_attach.json" out/sim$v/
  for m in out/sim$v/*_g1_attach.mp4; do
    c=$(basename $m _g1_attach.mp4)
    if [ -z "$v" ]; then sj=out/traj/${c}_summary.json; else sj=out/traj_var/${c}_vda_kabsch_summary.json; fi
    ev=$(python3 -c "import json;s=json.load(open('$sj'));print(s.get('grasp_t') or '',s.get('release_t') or '')")
    docker run --rm --user $(id -u):$(id -g) -v ~/vda_humanoid:/work vda-vision:cam python3 -I scripts/compose_compare.py videos720/$c.avi out/sim$v/${c}_g1_attach.mp4 out/videos$v/${c}_compare.mp4 $ev 2>&1 | tail -1
  done
done
echo SIDE_DONE
