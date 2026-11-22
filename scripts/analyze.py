import numpy as np, json, glob, sys
from scipy.spatial.transform import Rotation as R
d0 = sys.argv[1]
for f in sorted(glob.glob(f"{d0}/IMG_*_g1_replay_attach.npz")):
    d = np.load(f); jn = list(d["joint_names"]); q = d["q"]; s = json.loads(str(d["summary"]))
    w = [jn.index(n) for n in ("waist_yaw_joint", "waist_pitch_joint", "waist_roll_joint")]
    rv = R.from_quat(d["target_r"][:, [4, 5, 6, 3]]); ang = np.degrees(np.linalg.norm((rv[1:] * rv[:-1].inv()).as_rotvec(), axis=1)) * 50
    print(s["clip"], "waist range deg", np.ptp(np.degrees(q[:, w]), 0).round(1), "| R ang vel p95 %.0f deg/s" % np.percentile(ang, 95),
          "| wrist err %.1f/%.1f mm" % (s["right_wrist_track_err_mean"] * 1000, s["right_wrist_track_err_p95"] * 1000),
          "| mug->saucer %.1f cm" % (s["mug_on_saucer_final_xy"] * 100))
