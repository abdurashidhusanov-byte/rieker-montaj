# Natural voice: right channel only (left one clips), equal-power 30 ms crossfades at every cut,
# timeline lengths snapped to the video frame grid; light processing only.
import sys, json, subprocess, numpy as np
sys.path.insert(0, "plan"); from plan import END_CARD
SEGS = json.load(open("plan/segs2.json"))
SR, FPS, X = 48000, 25, 0.015
x = np.fromfile("cache/r48.raw", np.int16).astype(np.float32) / 32768
# girl's opening question: replace with DeepFilterNet(18 dB limit)+declick version (crackle on her mic)
USE_DF_GIRL = "--girl-df" in sys.argv
g = np.fromfile("cache/g_df18c.raw", np.int16).astype(np.float32) / 32768
g0 = int(26.85 * SR); f = int(0.02 * SR); w = np.ones(len(g), np.float32)
w[:f] = np.linspace(0, 1, f); w[-f:] = np.linspace(1, 0, f)
if USE_DF_GIRL: x[g0:g0 + len(g)] = x[g0:g0 + len(g)] * (1 - w) + g * w
lens = [round((b - a) * FPS) / FPS for a, b, _ in SEGS]
total = sum(lens) + END_CARD
out = np.zeros(int(total * SR) + SR, np.float32)
o = 0.0
for i, (a, b, _) in enumerate(SEGS):
    d = lens[i]
    cont_prev = i > 0 and abs(SEGS[i-1][1] - a) < 1e-6
    cont_next = i + 1 < len(SEGS) and abs(SEGS[i+1][0] - b) < 1e-6
    pre = 0 if (i == 0 or cont_prev) else X
    post = X if (i + 1 < len(SEGS) and not cont_next) else (0 if cont_next else 0.02)
    s0 = int(round((a - pre) * SR)); n = int(round((d + pre + post) * SR))
    seg = x[s0:s0 + n].copy()
    k_in, k_out = int(2 * pre * SR), int(2 * post * SR)
    if i == 0:
        k = int(0.03 * SR); seg[:k] *= np.sin(np.linspace(0, np.pi / 2, k)) ** 2
    if k_in: seg[:k_in] *= np.sin(np.linspace(0, np.pi / 2, k_in))
    if k_out: seg[-k_out:] *= np.cos(np.linspace(0, np.pi / 2, k_out))
    if i == len(SEGS) - 1:
        k = int(0.04 * SR); seg[-k:] *= np.cos(np.linspace(0, np.pi / 2, k)) ** 2
    p0 = int(round((o - pre) * SR))
    out[p0:p0 + len(seg)] += seg
    o += d
out = out[:int(total * SR)]
(np.clip(out, -1, 1) * 32767).astype(np.int16).tofile("cache/cut.raw")
SPD = float(sys.argv[1]) if len(sys.argv) > 1 else 1.1
if "--cut-only" in sys.argv: sys.exit(0)
subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "s16le", "-ar", str(SR), "-ac", "1", "-i", "cache/cut.raw",
                "-af", f"highpass=f=75,adeclick=w=20:o=75,atempo={SPD},"
                       "acompressor=threshold=-14dB:ratio=1.8:attack=15:release=200:makeup=1,"
                       "loudnorm=I=-14:TP=-1.5:LRA=11", "-ar", "48000", "-ac", "1", "cache/voice2.wav"], check=True)
print("cut len", total, "->", total / SPD)
