# Original light festive bed (synthesised): 112 BPM, C-G-Am-F, soft piano plucks, celesta bells, shaker, gentle kick, warm pad.
import sys, numpy as np, subprocess
SR = 48000; DUR = float(sys.argv[1]); BPM = 112; B = 60 / BPM; BAR = 4 * B
N = int((DUR + 3) * SR); L = np.zeros(N, np.float32); R = np.zeros(N, np.float32)
rng = np.random.default_rng(7)
def mid(n): return 440 * 2 ** ((n - 69) / 12)
def T(d): return np.arange(int(d * SR)) / SR
def add(sig, t, pan=0.0, g=1.0):
    i = int(t * SR); j = min(N, i + len(sig))
    if j <= i: return
    s = sig[:j - i] * g; L[i:j] += s * np.sqrt(0.5 * (1 - pan)); R[i:j] += s * np.sqrt(0.5 * (1 + pan))
def piano(n, d=1.2, v=0.06):
    t = T(d); f = mid(n); e = (1 - np.exp(-t * 500)) * np.exp(-t * 2.8)
    x = sum(np.sin(2 * np.pi * f * k * t) * a * np.exp(-t * k * 1.2) for k, a in ((1, 1), (2, 0.45), (3, 0.2), (4, 0.08)))
    return (x * e * v).astype(np.float32)
def bell(n, d=1.6, v=0.022):
    t = T(d); f = mid(n); e = (1 - np.exp(-t * 600)) * np.exp(-t * 2.6)
    x = np.sin(2 * np.pi * f * t) + 0.3 * np.sin(2 * np.pi * f * 3.0 * t) * np.exp(-t * 5)
    return (x * e * v).astype(np.float32)
def pad(notes, d, v=0.010):
    t = T(d); e = np.clip(t / 0.8, 0, 1) * np.clip((d - t) / 0.8, 0, 1); x = np.zeros_like(t)
    for n in notes:
        for det in (-0.12, 0.12): x += np.sin(2 * np.pi * mid(n) * (1 + det / 100) * t + rng.uniform(0, 6))
    return (x * e * v).astype(np.float32)
def kick():
    t = T(0.3); f = 50 + 60 * np.exp(-t * 32)
    return (np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 11) * 0.32).astype(np.float32)
SHK = None
def shaker():
    global SHK
    if SHK is None:
        n = int(0.07 * SR); x = rng.standard_normal(n).astype(np.float32); x = np.diff(x, prepend=0)
        t = np.arange(n) / SR; SHK = x * (1 - np.exp(-t * 300)) * np.exp(-t * 55) * 0.02
    return SHK
def bass(n, d, v=0.12):
    t = T(d); e = (1 - np.exp(-t * 150)) * np.clip((d - t) / 0.08, 0, 1) * np.exp(-t * 0.8)
    return (np.sin(2 * np.pi * mid(n) * t) * e * v).astype(np.float32)
CH = [([60, 64, 67, 72], 36), ([59, 62, 67, 71], 43), ([57, 60, 64, 69], 45), ([57, 60, 65, 69], 41)]
MEL = [76, 79, 81, 79, 77, 76, 74, 72]
t = 0.0; bar = 0
while t < DUR + 1:
    notes, bs = CH[bar % 4]
    add(pad([n + 12 for n in notes[:3]], BAR + 0.5), t)
    add(bass(bs, BAR * 0.9), t); add(bass(bs + 7, B * 0.9, 0.06), t + 2.5 * B)
    for q in range(4):
        if q in (0, 2) and bar >= 1: add(kick(), t + q * B)
        for h in (0.5, 0.75): add(shaker(), t + (q + h) * B, pan=0.35, g=1.0 if h == 0.5 else 0.5)
    for s_, k in ((0, 0), (0.5, 1), (1, 2), (1.5, 3), (2, 1), (2.5, 2), (3, 0), (3.5, 2)):   # arpeggio
        add(piano(notes[k], 1.0, 0.045), t + s_ * B, pan=-0.2 + 0.1 * k)
    if bar % 2 == 1 or bar >= 4:
        m = MEL[(bar * 2) % 8]; add(bell(m + 12), t + 0.02, pan=0.25); add(bell(MEL[(bar * 2 + 1) % 8] + 12, 1.4, 0.016), t + 2 * B, pan=-0.25)
    t += BAR; bar += 1
mix = np.stack([L, R], 1)[:int(DUR * SR)]
fi = int(0.4 * SR); fo = int(2.5 * SR)
mix[:fi] *= np.linspace(0, 1, fi)[:, None]; mix[-fo:] *= np.linspace(1, 0, fo)[:, None] ** 1.5
mix /= np.abs(mix).max() + 1e-9; mix *= 0.8
(mix * 32767).astype(np.int16).tofile('work/music.raw')
subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 's16le', '-ar', str(SR), '-ac', '2', '-i', 'work/music.raw',
                '-af', 'aecho=0.8:0.6:110:0.18,loudnorm=I=-20:TP=-3', '-ar', '48000', 'work/music.wav'], check=True)
print('music ok')
