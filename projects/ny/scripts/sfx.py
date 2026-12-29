# synthesised SFX (no samples): whoosh, pop, ting, bell, boom, shimmer, click -> cache/sfx.wav
import json, sys, numpy as np, subprocess
SR = 48000; DUR = float(sys.argv[1]); rng = np.random.default_rng(5)
L = np.zeros(int((DUR + 2) * SR), np.float32); R = L.copy()
def T(d): return np.arange(int(d * SR)) / SR
def bp(x, lo, hi):
    X = np.fft.rfft(x); f = np.fft.rfftfreq(len(x), 1 / SR); X[(f < lo) | (f > hi)] = 0; return np.fft.irfft(X, len(x)).astype(np.float32)
def whoosh():
    d = 0.55; t = T(d); n = rng.standard_normal(len(t)).astype(np.float32)
    out = np.zeros_like(n); seg = 2048
    for i in range(0, len(n), seg):   # moving band: low -> high -> low
        u = i / len(n); fc = 300 + 3500 * np.sin(np.pi * u) ** 2
        out[i:i + seg] = bp(n[i:i + seg], fc * 0.5, fc * 1.6)
    env = np.sin(np.pi * np.clip(t / d, 0, 1)) ** 2.2
    return out * env * 0.35, (-0.6, 0.6)
def pop():
    t = T(0.16); f = 900 * np.exp(-t * 30) + 220
    return (np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 32) * 0.28).astype(np.float32), (0, 0)
def ting():
    t = T(0.9); x = sum(a * np.sin(2 * np.pi * f * t) * np.exp(-t * dcy) for f, a, dcy in ((2093, 0.5, 5), (3136, 0.3, 7), (5274, 0.15, 10)))
    return (x * 0.20).astype(np.float32), (0.2, 0.2)
def bell():
    t = T(1.8); x = np.zeros_like(t)
    for f, a, dcy in ((1318.5, 0.6, 2.2), (1318.5 * 2.76, 0.25, 4), (1318.5 * 5.4, 0.12, 7), (1976, 0.35, 2.8)):
        x += a * np.sin(2 * np.pi * f * t) * np.exp(-t * dcy)
    sh = rng.standard_normal(len(t)).astype(np.float32); sh = bp(sh, 6000, 12000) * np.exp(-t * 14) * 0.4
    return ((x + sh) * 0.16).astype(np.float32), (-0.1, 0.1)
def boom():
    t = T(1.3); f = 42 + 90 * np.exp(-t * 18)
    sub = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 3.2)
    n = bp(rng.standard_normal(len(t)).astype(np.float32), 80, 900) * np.exp(-t * 9) * 0.5
    return ((sub + n) * 0.42).astype(np.float32), (0, 0)
def shimmer():
    t = T(1.4); x = np.zeros_like(t)
    for k, n in enumerate([84, 88, 91, 96, 100, 103]):
        f = 440 * 2 ** ((n - 69) / 12); st = k * 0.06; tt = np.clip(t - st, 0, None)
        x += (t >= st) * np.sin(2 * np.pi * f * tt) * np.exp(-tt * 4.5) * 0.25
    return (x * 0.22).astype(np.float32), (-0.4, 0.4)
def click():
    t = T(0.05); n = rng.standard_normal(len(t)).astype(np.float32)
    return (bp(n, 1500, 6000) * np.exp(-t * 160) * 0.5).astype(np.float32), (0, 0)
GEN = dict(whoosh=whoosh, pop=pop, ting=ting, bell=bell, boom=boom, shimmer=shimmer, click=click)
for name, t0 in json.load(open("cache/sfx_events.json")):
    x, (pl, pr) = GEN[name](); i = int(max(0, t0) * SR); j = min(len(L), i + len(x))
    if name == "whoosh":   # stereo sweep left -> right
        p = np.linspace(pl, pr, j - i)
    else: p = np.full(j - i, (pl + pr) / 2)
    L[i:j] += x[:j - i] * np.sqrt(0.5 * (1 - p)); R[i:j] += x[:j - i] * np.sqrt(0.5 * (1 + p))
mix = np.stack([L, R], 1)[:int(DUR * SR)]
(np.clip(mix, -1, 1) * 32767).astype(np.int16).tofile("cache/sfx.raw")
subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "s16le", "-ar", "48000", "-ac", "2", "-i", "cache/sfx.raw", "-af", "volume=0.9", "cache/sfx.wav"], check=True)
print("sfx ok")
