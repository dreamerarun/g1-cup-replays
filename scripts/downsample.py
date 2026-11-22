"""Decode a 4K clip once; write every `stride`-th frame at 1280x720 as high-quality MJPEG AVI."""
import sys, cv2
src, dst, stride = sys.argv[1], sys.argv[2], int(sys.argv[3])
cap = cv2.VideoCapture(src); fps = cap.get(cv2.CAP_PROP_FPS)
wr = cv2.VideoWriter(dst, cv2.VideoWriter_fourcc(*"MJPG"), fps / stride, (1280, 720))
wr.set(cv2.VIDEOWRITER_PROP_QUALITY, 95)
i = 0
while True:
    ok, f = cap.read()
    if not ok: break
    if i % stride == 0: wr.write(cv2.resize(f, (1280, 720), interpolation=cv2.INTER_AREA))
    i += 1
wr.release(); print(dst, i, "src frames", fps, "fps")
