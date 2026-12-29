# Cut audio per EDL from each source's clean (right) channel, 30 ms equal-power crossfades, frame-grid lengths.
import sys, json, numpy as np, subprocess
sys.path.insert(0, "plan"); from plan import END_CARD
SEGS = json.load(open("plan/segs.json")); SR, FPS, X = 48000, 25, 0.015
SRC = {"girl": np.fromfile("cache/g48.raw", np.int16).astype(np.float32) / 32768,
       "tim": np.fromfile("cache/t48.raw", np.int16).astype(np.float32) / 32768}
lens = [round((b - a) * FPS) / FPS for _, a, b, _ in SEGS]
total = sum(lens) + END_CARD
out = np.zeros(int(total * SR) + SR, np.float32); o = 0.0
for i, (src, a, b, _) in enumerate(SEGS):
    d = lens[i]; x = SRC[src]
    cp = i > 0 and SEGS[i-1][0] == src and abs(SEGS[i-1][2] - a) < 1e-6
    cn = i + 1 < len(SEGS) and SEGS[i+1][0] == src and abs(SEGS[i+1][1] - b) < 1e-6
    pre = 0 if (i == 0 or cp) else X
    post = 0 if cn else (X if i + 1 < len(SEGS) else 0)
    s0 = int(round((a - pre) * SR)); seg = x[s0:s0 + int(round((d + pre + post) * SR))].copy()
    ki, ko = int(2 * pre * SR), int(2 * post * SR)
    if i == 0: k = int(0.02 * SR); seg[:k] *= np.linspace(0, 1, k)
    if ki: seg[:ki] *= np.sin(np.linspace(0, np.pi / 2, ki))
    if ko: seg[-ko:] *= np.cos(np.linspace(0, np.pi / 2, ko))
    if i == len(SEGS) - 1: k = int(0.08 * SR); seg[-k:] *= np.cos(np.linspace(0, np.pi / 2, k))
    p0 = int(round((o - pre) * SR)); out[p0:p0 + len(seg)] += seg; o += d
out = out[:int(total * SR)]
(np.clip(out, -1, 1) * 32767).astype(np.int16).tofile("cache/cut.raw")
print("cut", total, "->", total / 1.15)
