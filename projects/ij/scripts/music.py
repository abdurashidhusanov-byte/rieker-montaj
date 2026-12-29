# Original soft deep-house bed + soft festive bells (synthesised): 118 BPM, Am7-Fmaj7-Cmaj7-G6, soft kick, offbeat hat, warm chord stabs, sub bass.
import sys, numpy as np, subprocess
SR = 48000; DUR = float(sys.argv[1]); BPM = 118; B = 60 / BPM; BAR = 4 * B
N = int((DUR + 2) * SR); L = np.zeros(N, np.float32); R = np.zeros(N, np.float32)
rng = np.random.default_rng(5)
def mid(n): return 440 * 2 ** ((n - 69) / 12)
def T(d): return np.arange(int(d * SR)) / SR
def add(sig, t, pan=0.0):
    i = int(t * SR); j = min(N, i + len(sig))
    if j <= i: return
    s = sig[:j - i]; L[i:j] += s * np.sqrt(0.5 * (1 - pan)); R[i:j] += s * np.sqrt(0.5 * (1 + pan))
def lp(x, a):  # one-pole lowpass
    y = np.empty_like(x); acc = 0.0
    for i in range(len(x)): acc += a * (x[i] - acc); y[i] = acc
    return y
def kick():
    t = T(0.35); f = 48 + 70 * np.exp(-t * 30)
    return (np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 9) * 0.5).astype(np.float32)
HAT = None
def hat():
    global HAT
    if HAT is None:
        n = int(0.06 * SR); x = rng.standard_normal(n).astype(np.float32); x = np.diff(np.diff(x, prepend=0), prepend=0)
        HAT = x * np.exp(-np.arange(n) / SR * 70) * 0.035
    return HAT
def stab(notes, d=0.42, v=0.05):
    t = T(d); e = (1 - np.exp(-t * 300)) * np.exp(-t * 5.5); x = np.zeros_like(t)
    for n in notes:
        for det in (-0.08, 0.08):
            ph = 2 * np.pi * mid(n) * (1 + det / 100) * t; x += np.sin(ph) + 0.3 * np.sin(2 * ph)
    return (lp((x * e).astype(np.float32), 0.18) * v).astype(np.float32)
def pad(notes, d, v=0.012):
    t = T(d); e = np.clip(t / 0.6, 0, 1) * np.clip((d - t) / 0.6, 0, 1); x = np.zeros_like(t)
    for n in notes: x += np.sin(2 * np.pi * mid(n) * t + rng.uniform(0, 6))
    return (x * e * v).astype(np.float32)
def bass(f, d, v=0.16):
    t = T(d); e = (1 - np.exp(-t * 200)) * np.clip((d - t) / 0.05, 0, 1)
    return (np.sin(2 * np.pi * f * t) * e * v).astype(np.float32)
def bell(f, d=1.4, v=0.018):
    t = T(d); e = (1 - np.exp(-t * 400)) * np.exp(-t * 3.2)
    x = np.sin(2 * np.pi * f * t) + 0.35 * np.sin(2 * np.pi * f * 2.76 * t) * np.exp(-t * 6) + 0.15 * np.sin(2 * np.pi * f * 5.4 * t) * np.exp(-t * 10)
    return (x * e * v).astype(np.float32)
CH = [([57, 60, 64, 67], 45), ([53, 57, 60, 64], 41), ([48, 52, 55, 59], 48), ([55, 59, 62, 64], 43)]
t = 0.0; bar = 0
while t < DUR + 1:
    notes, bs = CH[bar % 4]
    add(pad([n + 12 for n in notes], BAR + 0.4), t)
    for q in range(4):
        add(kick(), t + q * B)
        add(hat(), t + q * B + B / 2, pan=0.3)
        add(bass(mid(bs - 12), B * 0.45), t + q * B + B / 2)
    for s in (0.5, 1.5, 2.75, 3.5): add(stab(notes), t + s * B, pan=-0.15)
    for s_, n in ((0.0, 12), (1.0, 19), (2.0, 16), (3.0, 24)):
        add(bell(mid(notes[0] + n + 12)), t + s_ * B + 0.02, pan=0.25 if s_ % 2 else -0.25)
    t += BAR; bar += 1
mix = np.stack([L, R], 1)[:int(DUR * SR)]
fi = int(0.3 * SR); fo = int(2.0 * SR)
mix[:fi] *= np.linspace(0, 1, fi)[:, None]; mix[-fo:] *= np.linspace(1, 0, fo)[:, None] ** 1.5
mix /= np.abs(mix).max() + 1e-9; mix *= 0.8
(mix * 32767).astype(np.int16).tofile('work/music.raw')
subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 's16le', '-ar', str(SR), '-ac', '2', '-i', 'work/music.raw',
                '-af', 'aecho=0.8:0.5:90:0.15,loudnorm=I=-24:TP=-4', '-ar', '48000', 'work/music.wav'], check=True)
print('music ok')
