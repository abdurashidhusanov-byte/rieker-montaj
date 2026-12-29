# micro-pause removal per scene (word onsets protected) -> plan/segs.json [src,a,b,kind]
import sys, json, numpy as np
sys.path.insert(0, "plan"); from plan import SCENES
SR = 48000; HOP, WIN = 0.01, 0.03
PAD_END, PAD_ON, MINRUN, MINPIECE = 0.09, 0.13, 0.25, 0.40
Y, TH = {}, {}
def env(y, a, b):
    ts = np.arange(a, b, HOP)
    return ts, np.array([20 * np.log10(np.sqrt(np.mean(y[int(t*SR):int((t+WIN)*SR)] ** 2)) + 1e-9) for t in ts])
for src in sorted({s[0] for s in SCENES}):
    x = np.fromfile(f"cache/a_{src}.raw", np.int16).astype(np.float32) / 32768
    Y[src] = x - np.convolve(x, np.ones(480) / 480, "same")
    _, e = env(Y[src], 0, len(x) / SR - 0.1); TH[src] = np.percentile(e, 8) + 12
out = []; ncut = 0
for src, a, b, kind in SCENES:
    ts, e = env(Y[src], a, b); q = e < TH[src]; cuts = []; i = 0
    while i < len(ts):
        if q[i]:
            j = i
            while j < len(ts) and q[j]: j += 1
            t0, t1 = ts[i], ts[j-1] + WIN
            if i > 0 and j < len(ts) and t1 - t0 >= MINRUN and t0 - a >= MINPIECE and b - t1 >= MINPIECE:
                c0, c1 = t0 + PAD_END, t1 - PAD_ON
                if c1 - c0 >= 0.06: cuts.append((c0, c1))
            i = j
        else: i += 1
    p0 = a
    for c0, c1 in cuts: out.append([src, round(p0, 3), round(c0, 3), kind]); p0 = c1; ncut += 1
    out.append([src, round(p0, 3), round(b, 3), kind])
print(ncut, "pauses;", round(sum(b-a for _,a,b,_ in SCENES),2), "->", round(sum(b-a for _,a,b,_ in out),2), {k: round(v,1) for k,v in TH.items()})
for o in out: print(o)
json.dump(out, open("plan/segs.json", "w"))
