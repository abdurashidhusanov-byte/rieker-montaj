# Original soft background bed (synthesised here, no third-party music): warm e-piano chords,
# round sub bass, soft kick + brushed hats, 88 BPM, low-passed, gentle fade in/out.
import sys, numpy as np, subprocess
SR = 48000; DUR = float(sys.argv[1]); BPM = 104; BEAT = 60 / BPM; BAR = 4 * BEAT
N = int((DUR + 1) * SR); L = np.zeros(N, np.float32); R = np.zeros(N, np.float32)
rng = np.random.default_rng(7)
def midi(n): return 440 * 2 ** ((n - 69) / 12)
def add(sig, t, pan=0.0, g=1.0):
    i = int(t * SR); j = min(N, i + len(sig))
    if j <= i: return
    s = sig[:j - i] * g
    L[i:j] += s * np.sqrt(0.5 * (1 - pan)); R[i:j] += s * np.sqrt(0.5 * (1 + pan))
def epiano(f, dur, vel=0.18):
    t = np.arange(int(dur * SR)) / SR
    env = np.exp(-t * 1.6) * (1 - np.exp(-t * 200))
    tone = (np.sin(2*np.pi*f*t) + 0.35*np.sin(2*np.pi*2*f*t)*np.exp(-t*4) + 0.12*np.sin(2*np.pi*3.01*f*t)*np.exp(-t*7))
    trem = 1 + 0.12 * np.sin(2 * np.pi * 4.2 * t)
    rel = np.clip((dur - t) / 0.25, 0, 1)
    return (tone * env * trem * rel * vel).astype(np.float32)
def bass(f, dur):
    t = np.arange(int(dur * SR)) / SR
    env = (1 - np.exp(-t * 60)) * np.exp(-t * 0.9) * np.clip((dur - t) / 0.1, 0, 1)
    return ((np.sin(2*np.pi*f*t) + 0.15*np.sin(2*np.pi*2*f*t)) * env * 0.22).astype(np.float32)
def kick():
    t = np.arange(int(0.35 * SR)) / SR; f = 48 + 70 * np.exp(-t * 30)
    return (np.sin(2*np.pi*np.cumsum(f)/SR) * np.exp(-t * 9) * 0.30).astype(np.float32)
def hat(v):
    n = int(0.06 * SR); x = rng.standard_normal(n).astype(np.float32); x = np.diff(x, prepend=0)
    return x * np.exp(-np.arange(n) / SR * 70) * v
# Dmaj9 - Bm9 - Gmaj9 - A6/9   (voicings in MIDI)
CH = [([50, 57, 61, 64, 66], 38), ([47, 54, 57, 61, 62], 35), ([43, 54, 57, 59, 62], 31), ([45, 52, 57, 59, 64], 33)]
t = 0.0; bar = 0
while t < DUR:
    notes, b = CH[bar % 4]
    for k, n in enumerate(notes):
        add(epiano(midi(n + 12), BAR + 0.3, 0.10 if k else 0.12), t + 0.012 * k, pan=(k - 2) * 0.25)
    add(epiano(midi(notes[-1] + 12), BEAT * 1.5, 0.05), t + 2.5 * BEAT, pan=0.4)   # small answer note
    add(bass(midi(b), BAR * 0.95), t)
    if bar >= 1:                                   # drums enter after the first bar
        for q in range(4):
            if q in (0, 2): add(kick(), t + q * BEAT)
            for e in range(2):
                add(hat(0.035 if e else 0.05), t + q * BEAT + e * BEAT / 2 + 0.008, pan=0.3)
    t += BAR; bar += 1
mix = np.stack([L, R], 1)[:int(DUR * SR)]
# fade in 1.5 s, fade out last 2.0 s
n = len(mix); fi = int(1.5 * SR); fo = int(2.0 * SR)
mix[:fi] *= np.linspace(0, 1, fi)[:, None]; mix[-fo:] *= np.linspace(1, 0, fo)[:, None] ** 1.5
mix /= np.abs(mix).max() + 1e-9; mix *= 0.8
(mix * 32767).astype(np.int16).tofile("cache/music.raw")
subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "s16le", "-ar", str(SR), "-ac", "2", "-i", "cache/music.raw",
                "-af", "lowpass=f=7500,aecho=0.8:0.5:60|110:0.25|0.15,loudnorm=I=-30:TP=-6", "-ar", "48000", "cache/music.wav"], check=True)
print("music", DUR)
