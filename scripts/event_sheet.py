"""Contact sheet: source-video frames at detected grasp and release for every processed clip."""
import json, glob, os, cv2, numpy as np
rows = []
for f in sorted(glob.glob("/work/out/traj/*_summary.json")):
    c = os.path.basename(f).replace("_summary.json", ""); s = json.load(open(f))
    cap = cv2.VideoCapture(f"/work/videos720/{c}.avi"); fps = cap.get(5); cells = []
    for k in ("grasp_t", "release_t"):
        im = np.zeros((180, 320, 3), np.uint8)
        if k in s:
            cap.set(1, int(round(s[k] * fps))); ok, im0 = cap.read()
            if ok: im = cv2.resize(im0, (320, 180))
        cv2.putText(im, f"{c} {k[:-2]}={s.get(k, float('nan')):.2f}s", (5, 18), 0, 0.5, (0, 0, 255), 2); cells.append(im)
    rows.append(np.hstack(cells))
pairs = [np.hstack(rows[i:i + 2]) if i + 1 < len(rows) else np.hstack([rows[i], np.zeros_like(rows[i])]) for i in range(0, len(rows), 2)]
cv2.imwrite("/work/out/plots/events.jpg", np.vstack(pairs))
