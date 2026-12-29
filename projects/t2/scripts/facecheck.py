# Detect faces on the rendered (pre-speed) video and report frames where the caption bbox touches a face.
import json, sys, subprocess, numpy as np, cv2
W, H = 1080, 1920
cap = {int(k): v for k, v in json.load(open("cache/caplog.json")).items() if v}
fc = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
pc = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_profileface.xml")
p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", sys.argv[1], "-vf", "scale=540:960", "-f", "rawvideo", "-pix_fmt", "gray", "-"], stdout=subprocess.PIPE)
k = 0; bad = []
while True:
    b = p.stdout.read(540 * 960)
    if len(b) < 540 * 960: break
    if k % 3 == 0 and k in cap:
        g = np.frombuffer(b, np.uint8).reshape(960, 540)
        faces = list(fc.detectMultiScale(g, 1.1, 6, minSize=(60, 60)))
        faces += list(pc.detectMultiScale(g, 1.1, 6, minSize=(60, 60)))
        faces += [(540 - x - w, y, w, h) for x, y, w, h in pc.detectMultiScale(cv2.flip(g, 1), 1.1, 6, minSize=(60, 60))]
        x0, y0, x1, y1 = [v / 2 for v in cap[k]]
        for fx, fy, fw, fh in faces:
            # face box extended down to chin (+15%) and up to hairline (+20%)
            ex0, ey0, ex1, ey1 = fx, fy - 0.2 * fh, fx + fw, fy + 1.15 * fh
            if x0 < ex1 and x1 > ex0 and y0 < ey1 and y1 > ey0:
                bad.append((k, round(k / 25, 2), [int(v) for v in cap[k]], [int(2 * fx), int(2 * fy), int(2 * fw), int(2 * fh)])); break
    k += 1
print(len(bad), "overlapping frames")
for b_ in bad: print(b_)
