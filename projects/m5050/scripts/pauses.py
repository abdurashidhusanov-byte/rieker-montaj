# Find internal pauses and build SEGS2 with micro-pauses removed (word onsets protected).
import sys, numpy as np, json
sys.path.insert(0, "plan"); from plan import SEGS
SR = 48000
x = np.fromfile("cache/r48.raw", np.int16).astype(np.float32) / 32768
# highpass ~100 Hz (one-pole x2)
def hp(s, fc=100):
    a = np.exp(-2*np.pi*fc/SR); y = np.empty_like(s); prev_x = prev_y = 0.0
    # vectorised via lfilter-free approach: y[n]=a*(y[n-1]+x[n]-x[n-1])
    from itertools import accumulate
    return s - np.convolve(s, np.ones(int(SR/fc))/int(SR/fc), mode="same")
y = hp(x)
HOP = 0.01; WIN = 0.03
def env(a, b):
    ts = np.arange(a, b, HOP)
    e = np.array([np.sqrt(np.mean(y[int(t*SR):int((t+WIN)*SR)]**2)) + 1e-9 for t in ts])
    return ts, 20*np.log10(e)
_, full = env(26, 91); floor = np.percentile(full, 8)
TH = floor + float(sys.argv[1] if len(sys.argv)>1 else 9)
PAD_END, PAD_ON = 0.09, 0.13
MINRUN, MINPIECE = 0.25, 0.40
print("floor", round(floor, 1), "th", round(TH, 1), file=sys.stderr)
# merged ranges
R = []
for a, b, _ in SEGS:
    if R and abs(R[-1][1]-a) < 1e-6: R[-1][1] = b
    else: R.append([a, b])
cuts = []
for a, b in R:
    ts, e = env(a, b)
    quiet = e < TH
    i = 0
    while i < len(ts):
        if quiet[i]:
            j = i
            while j < len(ts) and quiet[j]: j += 1
            t0, t1 = ts[i], ts[j-1] + WIN
            if i > 0 and j < len(ts) and t1 - t0 >= MINRUN:
                c0, c1 = t0 + PAD_END, t1 - PAD_ON
                if c1 - c0 >= 0.06: cuts.append((round(c0, 3), round(c1, 3)))
            i = j
        else: i += 1
# apply cuts to SEGS
out = []
for a, b, m in SEGS:
    pieces = [[a, b]]
    for c0, c1 in cuts:
        if c1 <= a or c0 >= b: continue
        p = pieces[-1]
        left = (p[0], min(c0, p[1])); right = (max(c1, p[0]), p[1])
        ok_l = left[1] - left[0] >= MINPIECE or c0 <= a
        ok_r = right[1] - right[0] >= MINPIECE or c1 >= b
        if not (ok_l and ok_r): continue
        pieces.pop()
        if c0 > a: pieces.append(list(left))
        if c1 < b: pieces.append(list(right))
    out += [(round(p[0], 3), round(p[1], 3), m) for p in pieces if p[1] - p[0] > 0.05]
tot0 = sum(b-a for a, b, _ in SEGS); tot1 = sum(b-a for a, b, _ in out)
print(len(cuts), "cuts;", round(tot0, 2), "->", round(tot1, 2), file=sys.stderr)
open("plan/segs2.json", "w").write(json.dumps(out))
for c in cuts: print(c)
