import sys, json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
d = np.load(sys.argv[1]); t = d["t"]; H = d["hands"]; C = d["cam_pos"]; s = json.loads(str(d["summary"]))
fig, ax = plt.subplots(1, 3, figsize=(16, 5))
for k, c in [(0, "tab:green"), (1, "tab:blue")]:
    w = H[:, k, 0]; ax[0].plot(w[:, 1], w[:, 0], c, label=["right wrist", "left wrist"][k])
    ax[1].plot(t, w[:, 2], c, label=["R wrist z", "L wrist z"][k])
ax[0].plot(C[:, 1], C[:, 0], "k--", label="camera"); ax[0].add_patch(plt.Circle((0, 0), 0.055, color="r", alpha=.4))
if "mug_xy" in s: ax[0].add_patch(plt.Circle((s["mug_xy"][1], s["mug_xy"][0]), 0.04, color="k", alpha=.4, label="mug (detected)"))
ax[0].invert_xaxis(); ax[0].set_aspect("equal"); ax[0].set_xlabel("y (left +)"); ax[0].set_ylabel("x (forward +)"); ax[0].legend(fontsize=7)
ax[1].plot(t, C[:, 2], "k--", label="camera z"); ax[1].legend(fontsize=7); ax[1].set_xlabel("t (s)")
ax[2].plot(t, d["grip"], label="R thumb-index dist"); ax[2].plot(t, d["scale"], label="depth scale corr")
for e in ["grasp_t", "release_t"]:
    if e in s: [a.axvline(s[e], color="gray", ls=":") for a in ax[1:]]
ax[2].legend(fontsize=7); fig.suptitle(sys.argv[1].split("/")[-1]); fig.tight_layout(); fig.savefig(sys.argv[2], dpi=70)
