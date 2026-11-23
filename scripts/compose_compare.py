"""Side-by-side comparison video per episode: [your source clip | G1 external view | G1 point-of-view], time-synced.

Usage: python3 compose_compare.py <source.avi> <replay_g1.mp4 (ext|pov, 50 fps)> <out.mp4> [grasp_t release_t]
"""
import sys, cv2, numpy as np

src_p, sim_p, out_p = sys.argv[1:4]
ev = [float(x) for x in sys.argv[4:6]] if len(sys.argv) >= 6 else []
src, sim = cv2.VideoCapture(src_p), cv2.VideoCapture(sim_p)
fs, fm = src.get(cv2.CAP_PROP_FPS), sim.get(cv2.CAP_PROP_FPS)
ns, nm = int(src.get(cv2.CAP_PROP_FRAME_COUNT)), int(sim.get(cv2.CAP_PROP_FRAME_COUNT))
W, H = 640, 360
out = cv2.VideoWriter(out_p, cv2.VideoWriter_fourcc(*"mp4v"), 30, (3 * W, H + 28))
src_frames = []
while True:
    ok, f = src.read()
    if not ok:
        break
    src_frames.append(cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA))
T = min(len(src_frames) / fs, nm / fm)
last_sim = None
for k in range(int(T * 30)):
    t = k / 30.0
    s = src_frames[min(int(t * fs), len(src_frames) - 1)]
    sim.set(cv2.CAP_PROP_POS_FRAMES, min(int(t * fm), nm - 1)); ok, m = sim.read()
    m = m if ok else last_sim; last_sim = m
    h, w = m.shape[:2]
    ext, pov = cv2.resize(m[:, : w // 2], (W, H)), cv2.resize(m[:, w // 2:], (W, H))
    bar = np.full((28, 3 * W, 3), 30, np.uint8)
    phase = ""
    if ev:
        phase = "reach" if t < ev[0] else ("carry" if t < ev[1] else "placed")
    cv2.putText(bar, f"t={t:5.2f}s  {phase}", (8, 20), 0, 0.6, (255, 255, 255), 1)
    for i, lab in enumerate(["your video", "G1 in Isaac Sim (external)", "G1 seen from your camera position"]):
        cv2.putText(bar, lab, (i * W + 200, 20), 0, 0.55, (180, 220, 255), 1)
    out.write(np.vstack([bar, np.hstack([s, ext, pov])]))
out.release()
print(out_p, f"{T:.1f}s")
