import numpy as np, sys, json
SR = 48000
def load(src):
    x = np.fromfile(f"cache/{'g' if src=='girl' else 't'}48.raw", np.int16).astype(np.float32) / 32768
    return x - np.convolve(x, np.ones(480) / 480, "same")
Y = {s: load(s) for s in ("girl", "tim")}
def db(src, a, b):
    y = Y[src][int(a * SR):int(b * SR)]; return 20 * np.log10(np.sqrt(np.mean(y ** 2)) + 1e-9)
def refine(src, a, b):
    ts = np.arange(a - 0.35, a + 0.12, 0.01); st = min(ts, key=lambda t: db(src, t, t + 0.06))
    te = np.arange(b - 0.12, b + 0.35, 0.01); en = min(te, key=lambda t: db(src, t - 0.06, t))
    return round(float(st), 2), round(float(en), 2), round(db(src, st, st + 0.06), 1), round(db(src, en - 0.06, en), 1)
if __name__ == "__main__":
    for src, a, b in json.loads(sys.argv[1]):
        print(src, a, b, "->", refine(src, a, b))
