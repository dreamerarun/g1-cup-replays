"""Per-episode page/README rows from an Isaac replay summary (summary_attach.json) and the trajectory summaries.
usage: python3 episodes_json.py <summary_attach.json> <traj summary pattern with {c}> <out.json> [all clip names...]"""
import json, sys
summ, pat, out = sys.argv[1:4]
want = sys.argv[4:]
S = {e["clip"]: e for e in json.load(open(summ))}
rows = []
for c in (want or sorted(S)):
    try:
        t = json.load(open(pat.format(c=c)))
    except FileNotFoundError:
        t = {}
    e = S.get(c)
    if e is None or t.get("grasp_t") is None:
        rows.append(dict(clip=c, ok=False, why="no grasp/release found in the video" if t.get("grasp_t") is None else "not replayed"))
        continue
    fg = e.get("finger_gap_mm", {})
    rows.append(dict(clip=c, dur=round(e["sim_seconds"], 1), grasp=round(t["grasp_t"], 2), release=round(t["release_t"], 2),
                     err=round(1000 * e["right_wrist_track_err_mean"], 1), p95=round(1000 * e["right_wrist_track_err_p95"], 1),
                     place=round(100 * e["mug_on_saucer_final_xy"], 1), path=round(100 * e["mug_path_err_p90"], 1),
                     reach=e.get("reach_min_gap_mm"), carry=e.get("carry_min_gap_mm"),
                     fing=round(max(fg.values()), 1) if fg else None, palm=e.get("palm_gap_mm"),
                     shift=round(sum(x * x for x in e.get("mug_start_shift_mm", [0, 0, 0])) ** 0.5, 1),
                     pre=e.get("pre_shape_open"), ok=e["mug_on_saucer_final_xy"] < 0.04))
json.dump(rows, open(out, "w"))
print(out, len(rows), "rows,", sum(r["ok"] for r in rows), "placed")
