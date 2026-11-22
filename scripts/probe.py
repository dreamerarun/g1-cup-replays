"""Probe: run MediaPipe hands + MoGe-2 on a few frames of one clip, report timings and geometry."""
import sys, time, json, os
import numpy as np, cv2, torch
import mediapipe as mp
from mediapipe.tasks.python import vision, BaseOptions
from moge.model.v2 import MoGeModel

video, out_dir = sys.argv[1], sys.argv[2]
os.makedirs(out_dir, exist_ok=True)
cap = cv2.VideoCapture(video)
n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); fps = cap.get(cv2.CAP_PROP_FPS)
print("frames", n, "fps", fps, "size", cap.get(3), cap.get(4))

lm = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="/models/hand_landmarker.task"),
    running_mode=vision.RunningMode.IMAGE, num_hands=2,
    min_hand_detection_confidence=0.3, min_hand_presence_confidence=0.3))
model = MoGeModel.from_pretrained(sys.argv[3]).cuda().eval().half()

for fi in np.linspace(0, n - 5, 5).astype(int):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi)); ok, bgr = cap.read()
    bgr = cv2.resize(bgr, (1280, 720), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    t = time.time(); res = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)); t_mp = time.time() - t
    x = torch.tensor(rgb, device="cuda").permute(2, 0, 1).half() / 255
    torch.cuda.synchronize(); t = time.time()
    with torch.no_grad(): o = model.infer(x, use_fp16=True)
    torch.cuda.synchronize(); t_moge = time.time() - t
    P = o["points"].float().cpu().numpy(); M = o["mask"].cpu().numpy(); K = o["intrinsics"].float().cpu().numpy()
    hands = []
    for h, hd in zip(res.hand_landmarks, res.handedness):
        uv = np.array([[p.x * 1280, p.y * 720] for p in h])
        w = uv[0].astype(int)
        hands.append(dict(label=hd[0].category_name, score=round(hd[0].score, 2), wrist_px=w.tolist(),
                          wrist_xyz=P[w[1], w[0]].round(3).tolist()))
        for p in uv.astype(int): cv2.circle(bgr, tuple(p), 4, (0, 255, 0) if hd[0].category_name == "Right" else (255, 0, 0), -1)
    # red saucer
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    red = cv2.inRange(hsv, (0, 90, 70), (12, 255, 255)) | cv2.inRange(hsv, (168, 90, 70), (180, 255, 255))
    cs, _ = cv2.findContours(red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    sauc = None
    if cs:
        c = max(cs, key=cv2.contourArea); mo = cv2.moments(c)
        if mo["m00"] > 500:
            sauc = (int(mo["m10"] / mo["m00"]), int(mo["m01"] / mo["m00"])); cv2.drawContours(bgr, [c], -1, (0, 255, 255), 2)
    # depth colormap side-by-side
    d = np.where(M, P[..., 2], np.nan); dn = np.nan_to_num((d - np.nanmin(d)) / (np.nanmax(d) - np.nanmin(d) + 1e-6))
    dc = cv2.applyColorMap((dn * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    cv2.imwrite(f"{out_dir}/probe_{fi:05d}.jpg", np.hstack([bgr, dc])[::2, ::2])
    fov = 2 * np.degrees(np.arctan(0.5 / K[0, 0]))
    print(json.dumps(dict(frame=int(fi), t_mp=round(t_mp, 3), t_moge=round(t_moge, 3), hfov_deg=round(float(fov), 1),
                          depth_range=[round(float(np.nanmin(d)), 2), round(float(np.nanmax(d)), 2)],
                          saucer_px=sauc, saucer_xyz=(P[sauc[1], sauc[0]].round(3).tolist() if sauc else None), hands=hands)))
