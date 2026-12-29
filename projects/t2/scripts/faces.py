# Face tracking: tim (rotated 90° cw -> 2160x3840) and girl wide clip (girl left, Timur right)
import sys, json, subprocess, numpy as np, cv2
fc = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
pc = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_profileface.xml")
def det(g, minsz):
    f = list(fc.detectMultiScale(g, 1.1, 5, minSize=(minsz, minsz)))
    f += list(pc.detectMultiScale(g, 1.1, 5, minSize=(minsz, minsz)))
    f += [(g.shape[1]-x-w, y, w, h) for x, y, w, h in pc.detectMultiScale(cv2.flip(g, 1), 1.1, 5, minSize=(minsz, minsz))]
    return f
def run(src, vf, W, H, scale, step, t0, t1):
    out = []
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-ss", str(t0), "-t", str(t1 - t0), "-i", src, "-vf", f"fps={1/step},{vf}scale={W}:{H}",
                          "-f", "rawvideo", "-pix_fmt", "gray", "-"], stdout=subprocess.PIPE)
    k = 0
    while True:
        b = p.stdout.read(W * H)
        if len(b) < W * H: break
        g = np.frombuffer(b, np.uint8).reshape(H, W)
        out.append((t0 + k * step, [(x * scale + w * scale / 2, y * scale + h * scale / 2, w * scale) for x, y, w, h in det(g, 40)]))
        k += 1
    return out
# tim: rotated, analysed at 540x960 (scale 4)
tim = run("src/tim.mp4", "transpose=1,", 540, 960, 4.0, 0.5, 0, 150)
T = []
for t, fs in tim:
    fs = [f for f in fs if f[2] > 250 and f[1] < 2000]          # real face: big, upper half
    T.append({"t": t, "M": max(fs, key=lambda f: f[2]) if fs else None})
json.dump(T, open("plan/faces_tim.json", "w"))
# girl wide clip, analysed at 960x540 (scale 4)
gl = run("src/girl.mp4", "", 960, 540, 4.0, 0.25, 0, 10.7)
Gr = []
for t, fs in gl:
    L = [f for f in fs if f[0] < 1920 and f[2] > 200]; R = [f for f in fs if f[0] >= 1920 and f[2] > 200]
    Gr.append({"t": t, "L": max(L, key=lambda f: f[2]) if L else None, "R": max(R, key=lambda f: f[2]) if R else None})
json.dump(Gr, open("plan/faces_girl.json", "w"))
print("tim", sum(1 for o in T if o["M"]), len(T), "girl L", sum(1 for o in Gr if o["L"]), "R", sum(1 for o in Gr if o["R"]), len(Gr))
print("tim med", np.median([o["M"] for o in T if o["M"]], 0), "girlL", np.median([o["L"] for o in Gr if o["L"]], 0), "R", np.median([o["R"] for o in Gr if o["R"]], 0))
