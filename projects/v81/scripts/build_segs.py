# Remove micro-pauses inside every range (word onsets protected), write plan/segs.json
import sys, json, numpy as np
sys.path.insert(0, "plan"); from plan import SEGS, FILLERS
SR = 48000; HOP, WIN = 0.01, 0.03
PAD_END, PAD_ON, MINRUN, MINPIECE = 0.06, 0.09, 0.14, 0.30
Y = {}
for s, f in (("girl", "g48"), ("tim", "t48")):
    x = np.fromfile(f"cache/{f}.raw", np.int16).astype(np.float32) / 32768
    Y[s] = x - np.convolve(x, np.ones(480) / 480, "same")
def env(src, a, b):
    ts = np.arange(a, b, HOP); y = Y[src]
    return ts, np.array([20 * np.log10(np.sqrt(np.mean(y[int(t*SR):int((t+WIN)*SR)] ** 2)) + 1e-9) for t in ts])
TH = {}
for s in Y:
    _, e = env(s, 0, len(Y[s]) / SR - 0.1); TH[s] = np.percentile(e, 8) + 12
# merged continuous ranges per source
R = []
for src, a, b, _ in SEGS:
    if R and R[-1][0] == src and abs(R[-1][2] - a) < 1e-6: R[-1][2] = b
    else: R.append([src, a, b])
# trim leading / trailing silence at every jump (non-continuous edge)
SEGS = [list(s) for s in SEGS]
def first_voiced(src, a, b):
    ts, e = env(src, a, b); v = np.where(e >= TH[src])[0]; return ts[v[0]] if len(v) else a
def last_voiced(src, a, b):
    ts, e = env(src, a, b); v = np.where(e >= TH[src])[0]; return ts[v[-1]] + WIN if len(v) else b
for r_ in R:
    src, a, b = r_
    na = max(a, first_voiced(src, a, b) - PAD_ON); nb = min(b, last_voiced(src, a, b) + PAD_END)
    for s in SEGS:
        if s[0] == src and abs(s[1] - a) < 1e-6: s[1] = round(float(na), 3)
        if s[0] == src and abs(s[2] - b) < 1e-6: s[2] = round(float(nb), 3)
    r_[1], r_[2] = na, nb
cuts = [("tim", c0, c1) for c0, c1 in FILLERS]
for src, a, b in R:
    ts, e = env(src, a, b); q = e < TH[src]; i = 0
    while i < len(ts):
        if q[i]:
            j = i
            while j < len(ts) and q[j]: j += 1
            t0, t1 = ts[i], ts[j - 1] + WIN
            if i > 0 and j < len(ts) and t1 - t0 >= MINRUN:
                c0, c1 = t0 + PAD_END, t1 - PAD_ON
                if c1 - c0 >= 0.06: cuts.append((src, round(float(c0), 3), round(float(c1), 3)))
            i = j
        else: i += 1
cuts.sort()
mc = []
for c in cuts:
    if mc and mc[-1][0] == c[0] and c[1] <= mc[-1][2]: mc[-1] = (c[0], mc[-1][1], max(mc[-1][2], c[2]))
    else: mc.append(c)
cuts = mc
FSET = set(FILLERS)
out = []
for src, a, b, m in SEGS:
    pieces = [[a, b]]
    for s2, c0, c1 in cuts:
        if s2 != src or c1 <= a or c0 >= b: continue
        p = pieces[-1]
        if c0 >= p[1] or c1 <= p[0]: continue
        left = (p[0], min(c0, p[1])); right = (max(c1, p[0]), p[1])
        mp = 0.15 if (c0, c1) in FSET else MINPIECE
        if not ((left[1] - left[0] >= mp or c0 <= a) and (right[1] - right[0] >= mp or c1 >= b)): continue
        pieces.pop()
        if c0 > a: pieces.append(list(left))
        if c1 < b: pieces.append(list(right))
    out += [(src, round(p[0], 3), round(p[1], 3), m) for p in pieces if p[1] - p[0] > 0.05]
print(len(cuts), "pauses;", round(sum(b - a for _, a, b, _ in SEGS), 2), "->", round(sum(b - a for _, a, b, _ in out), 2), "s;", {k: round(v, 1) for k, v in TH.items()})
json.dump(out, open("plan/segs.json", "w"))
