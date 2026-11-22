#!/bin/bash
# Post-process every finished perception file (run inside vda-vision container, /work = ~/vda_humanoid).
# Pass 1 measures each clip's saucer size; pass 2 normalises all clips to the dataset median
# (or to SAUCER_DIAM if you measured the real saucer, e.g. SAUCER_DIAM=0.14).
cd /work; mkdir -p out/traj out/g1 out/plots
for f in out/perception/*.npz; do c=$(basename $f .npz); python3 -I scripts/postprocess.py $f out/traj/${c}_traj.npz > out/traj/${c}_pass1.json 2>/dev/null; done
REF=${SAUCER_DIAM:-$(python3 -c "
import json,glob,numpy as np
v=[json.load(open(f))['saucer_diam_est'] for f in glob.glob('out/traj/*_pass1.json')]
print(round(float(np.median([x for x in v if x])),4))")}
echo "saucer reference diameter: $REF m"
for f in out/perception/*.npz; do
  c=$(basename $f .npz)
  python3 -I scripts/postprocess.py $f out/traj/${c}_traj.npz --diam-ref $REF > out/traj/${c}_summary.json 2>/dev/null
  python3 -I scripts/plot_traj.py out/traj/${c}_traj.npz out/plots/${c}.png 2>/dev/null
  python3 -I scripts/make_robot_traj.py out/traj/${c}_traj.npz out/g1/${c}_g1.npz > out/g1/${c}_meta.json 2>/dev/null
  python3 -c "
import json; s=json.load(open('out/traj/${c}_summary.json')); m=json.load(open('out/g1/${c}_meta.json'))
print('${c}', 'right_valid=%.2f'%s['right_valid'], 'mug=%s'%('yes' if 'mug_xy' in s else 'NO'),
      'grasp=%s'%(round(s['grasp_t'],2) if 'grasp_t' in s else 'NO'), 'release=%s'%(round(s['release_t'],2) if 'release_t' in s else 'NO'),
      'drift_fix=%s'%(None if m.get('release_correction_xy') is None else round(sum(x*x for x in m['release_correction_xy'])**.5,3)))"
done
