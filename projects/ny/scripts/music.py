# Original festive bed (synthesised, no third-party music): celesta melody, pizzicato bass,
# warm pad, sleigh bells, soft kick/clap. 112 BPM, D major, I-vi-IV-V.  music.py DURATION
import sys, numpy as np, subprocess
SR = 48000; DUR = float(sys.argv[1]); BPM = 112; B = 60 / BPM; BAR = 4 * B
N = int((DUR + 2) * SR); L = np.zeros(N, np.float32); R = np.zeros(N, np.float32)
rng = np.random.default_rng(11)
def mid(n): return 440 * 2 ** ((n - 69) / 12)
def add(sig, t, pan=0.0, g=1.0):
    i = int(t * SR); j = min(N, i + len(sig))
    if j <= i or i < 0: return
    s = sig[:j - i] * g; L[i:j] += s * np.sqrt(0.5 * (1 - pan)); R[i:j] += s * np.sqrt(0.5 * (1 + pan))
def T(d): return np.arange(int(d * SR)) / SR
def celesta(f, d=1.2, v=0.16):
    t = T(d); e = np.exp(-t * 3.2) * (1 - np.exp(-t * 900))
    x = np.sin(2*np.pi*f*t) + 0.5*np.sin(2*np.pi*4*f*t)*np.exp(-t*9) + 0.25*np.sin(2*np.pi*2*f*t)*np.exp(-t*5)
    return (x * e * v).astype(np.float32)
def pizz(f, d=0.45, v=0.22):
    t = T(d); e = np.exp(-t * 7) * (1 - np.exp(-t * 400))
    x = np.sin(2*np.pi*f*t) + 0.3*np.sin(2*np.pi*2*f*t)*np.exp(-t*12)
    return (x * e * v).astype(np.float32)
def pad(notes, d, v=0.035):
    t = T(d); e = np.clip(t / 0.4, 0, 1) * np.clip((d - t) / 0.5, 0, 1); x = np.zeros_like(t)
    for n in notes:
        for det in (-0.12, 0.12): x += np.sin(2*np.pi*mid(n)*(1+det/100)*t + rng.uniform(0, 6))
    return (x * e * v).astype(np.float32)
def bell(v=0.05, d=0.09):   # sleigh bell shake: bright band-limited noise + few metallic partials
    n = int(d * SR); t = np.arange(n) / SR; x = rng.standard_normal(n).astype(np.float32)
    x = np.diff(np.diff(x, prepend=0), prepend=0)
    for f in (5200, 6800, 8300): x += 0.6 * np.sin(2*np.pi*f*t + rng.uniform(0, 6)).astype(np.float32)
    return x * np.exp(-t * 45) * (1 - np.exp(-t * 2000)) * v
def kick():
    t = T(0.3); f = 50 + 80 * np.exp(-t * 32)
    return (np.sin(2*np.pi*np.cumsum(f)/SR) * np.exp(-t * 11) * 0.30).astype(np.float32)
def clap():
    n = int(0.18 * SR); t = np.arange(n) / SR; x = rng.standard_normal(n).astype(np.float32)
    env = sum(np.exp(-np.clip(t - k * 0.011, 0, None) * 60) * (t >= k * 0.011) for k in range(3))
    return np.diff(x, prepend=0) * env * 0.05
CH = [([62, 66, 69, 74], 38), ([59, 62, 66, 71], 35), ([55, 59, 62, 67], 31), ([57, 61, 64, 69], 33)]
# original 2-bar melodic cells per chord (beats, midi) — written for this video
MEL = [[(0, 81), (1, 78), (1.5, 76), (2, 78), (3, 74)], [(0, 83), (1, 81), (2, 78), (2.5, 76), (3, 74)],
       [(0, 79), (0.5, 81), (1, 83), (2, 86), (3, 83)], [(0, 81), (1, 85), (2, 88), (3, 85), (3.5, 83)]]
t = 0.0; bar = 0
while t < DUR:
    notes, bs = CH[bar % 4]
    add(pad(notes, BAR + 0.3), t, pan=0)
    for q in range(4):
        add(pizz(mid(bs if q % 2 == 0 else bs + 7)), t + q * B, pan=-0.15)
        if bar >= 1:
            if q in (0, 2): add(kick(), t + q * B)
            if q in (1, 3): add(clap(), t + q * B, pan=0.1)
        for e in range(4):   # bells 16ths, accent on 8ths
            add(bell(0.05 if e % 2 == 0 else 0.028), t + q * B + e * B / 4 + 0.005 * rng.standard_normal(), pan=0.45)
    if bar >= 2 or bar == 0:
        for bt, n in MEL[bar % 4]:
            add(celesta(mid(n)), t + bt * B, pan=-0.25); add(celesta(mid(n + 12), 0.8, 0.04), t + bt * B + 0.01, pan=0.3)
    t += BAR; bar += 1
mix = np.stack([L, R], 1)[:int(DUR * SR)]
n = len(mix); fi = int(0.6 * SR); fo = int(2.4 * SR)
mix[:fi] *= np.linspace(0, 1, fi)[:, None]; mix[-fo:] *= np.linspace(1, 0, fo)[:, None] ** 1.6
mix /= np.abs(mix).max() + 1e-9; mix *= 0.8
(mix * 32767).astype(np.int16).tofile("cache/music.raw")
subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "s16le", "-ar", str(SR), "-ac", "2", "-i", "cache/music.raw",
                "-af", "aecho=0.8:0.6:70|130:0.22|0.14,loudnorm=I=-27:TP=-5", "-ar", "48000", "cache/music.wav"], check=True)
print("music", DUR)
