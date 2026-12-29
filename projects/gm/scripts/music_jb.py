# "Jingle Bells" (J. L. Pierpont, 1857 — public domain), own synthesized arrangement: celesta+piano melody, sleigh bells, stride piano, bass, soft kick.
import sys, numpy as np, subprocess
SR = 48000; DUR = float(sys.argv[1]); BPM = 128; B = 60 / BPM; BAR = 4 * B
N = int((DUR + 4) * SR); L = np.zeros(N, np.float32); R = np.zeros(N, np.float32); rng = np.random.default_rng(3)
def mid(n): return 440 * 2 ** ((n - 69) / 12)
def T(d): return np.arange(int(d * SR)) / SR
def add(sig, t, pan=0.0, g=1.0):
    i = int(t * SR); j = min(N, i + len(sig))
    if j > i: s = sig[:j - i] * g; L[i:j] += s * np.sqrt(0.5 * (1 - pan)); R[i:j] += s * np.sqrt(0.5 * (1 + pan))
def piano(n, d, v):
    t = T(d + 0.4); f = mid(n); e = (1 - np.exp(-t * 600)) * np.exp(-t * 2.6) * np.clip((d + 0.4 - t) / 0.3, 0, 1)
    return (sum(np.sin(2 * np.pi * f * k * t) * a * np.exp(-t * k * 1.4) for k, a in ((1, 1), (2, .5), (3, .22), (4, .1))) * e * v).astype(np.float32)
def celesta(n, d, v):
    t = T(d + 0.8); f = mid(n); e = (1 - np.exp(-t * 800)) * np.exp(-t * 3.0)
    return ((np.sin(2 * np.pi * f * t) + 0.25 * np.sin(2 * np.pi * f * 4 * t) * np.exp(-t * 8)) * e * v).astype(np.float32)
def bass(n, d, v=0.13):
    t = T(d); e = (1 - np.exp(-t * 200)) * np.clip((d - t) / 0.05, 0, 1) * np.exp(-t * 1.5)
    return ((np.sin(2 * np.pi * mid(n) * t) + 0.2 * np.sin(4 * np.pi * mid(n) * t)) * e * v).astype(np.float32)
def kick():
    t = T(0.28); f = 52 + 60 * np.exp(-t * 32); return (np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 12) * 0.28).astype(np.float32)
SB = []
for k in range(4):   # sleigh bells: cluster of tiny metallic partials
    t = T(0.18); x = np.zeros_like(t)
    for _ in range(8):
        f = rng.uniform(5000, 9500); x += np.sin(2 * np.pi * f * t + rng.uniform(0, 6)) * np.exp(-t * rng.uniform(25, 45))
    x += rng.standard_normal(len(t)) * 0.3 * np.exp(-t * 60); SB.append((x * (1 - np.exp(-t * 900)) * 0.012).astype(np.float32))
E_, F, G, C, D = 76, 77, 79, 72, 74
q, h, w, e_, dq = 1, 2, 4, 0.5, 1.5
MEL = [[(E_, q), (E_, q), (E_, h)], [(E_, q), (E_, q), (E_, h)], [(E_, q), (G, q), (C, dq), (D, e_)], [(E_, w)],
       [(F, q), (F, q), (F, dq), (F, e_)], [(F, q), (E_, q), (E_, q), (E_, e_), (E_, e_)], [(E_, q), (D, q), (D, q), (E_, q)], [(D, h), (G, h)],
       [(E_, q), (E_, q), (E_, h)], [(E_, q), (E_, q), (E_, h)], [(E_, q), (G, q), (C, dq), (D, e_)], [(E_, w)],
       [(F, q), (F, q), (F, dq), (F, e_)], [(F, q), (E_, q), (E_, q), (E_, e_), (E_, e_)], [(G, q), (G, q), (F, q), (D, q)], [(C, w)]]
CH = ['C', 'C', 'C', 'C', 'F', 'C', 'D7', 'G7', 'C', 'C', 'C', 'C', 'F', 'C', 'G7', 'C']
CHN = {'C': ([60, 64, 67], 48, 55), 'F': ([60, 65, 69], 53, 48), 'D7': ([60, 62, 66], 50, 57), 'G7': ([59, 62, 65], 55, 50)}
t0 = 0.0; rep = 0
while t0 < DUR + 1:
    for bi in range(16):
        tb = t0 + bi * BAR
        if tb > DUR + 1: break
        notes, r1, r2 = CHN[CH[bi]]
        add(bass(r1 - 12, B * 0.9), tb); add(bass(r2 - 12, B * 0.9, 0.10), tb + 2 * B)
        for qq in (1, 3): add(sum(piano(n, B * 0.5, 0.022) for n in notes), tb + qq * B, pan=-0.15)   # off-beat stride chords
        if rep > 0 or bi >= 4:
            for qq in (0, 2): add(kick(), tb + qq * B)
        for k in range(8): add(SB[k % 4], tb + k * B / 2, pan=0.4, g=1.0 if k % 2 else 0.6)
        tt = tb
        for n, d in MEL[bi]:
            add(celesta(n + 12, d * B, 0.05), tt, pan=0.15)
            add(piano(n, d * B * 0.9, 0.035 if rep % 2 == 0 else 0.028), tt, pan=-0.05)
            if rep % 2 == 1: add(piano(n - 12, d * B * 0.9, 0.02), tt)
            tt += d * B
    t0 += 16 * BAR; rep += 1
mix = np.stack([L, R], 1)[:int(DUR * SR)]
fi = int(0.3 * SR); fo = int(2.5 * SR)
mix[:fi] *= np.linspace(0, 1, fi)[:, None]; mix[-fo:] *= np.linspace(1, 0, fo)[:, None] ** 1.5
mix /= np.abs(mix).max() + 1e-9; mix *= 0.8
(mix * 32767).astype(np.int16).tofile('work/music.raw')
subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 's16le', '-ar', str(SR), '-ac', '2', '-i', 'work/music.raw',
                '-af', 'aecho=0.8:0.6:120:0.2,highpass=f=40,loudnorm=I=-20:TP=-3', '-ar', '48000', 'work/music.wav'], check=True)
print('music ok')
