import sys, subprocess, json
sys.path.insert(0, "plan"); from plan import SEGS, END_CARD
# merge continuous ranges
R = []
for a, b, _ in SEGS:
    if R and abs(R[-1][1] - a) < 1e-6: R[-1][1] = b
    else: R.append([a, b])
FPS = 25
parts = []; fl = []
for i, (a, b) in enumerate(R):
    # length snapped to frame grid of the video timeline (sum of per-seg frame counts)
    n = sum(round((sb - sa) * FPS) for sa, sb, _ in SEGS if sa >= a - 1e-6 and sb <= b + 1e-6)
    d = n / FPS
    fl.append(f"[0:a]atrim={a:.3f}:{a + d:.3f},asetpts=PTS-STARTPTS,afade=t=in:d=0.02,afade=t=out:st={d - 0.025:.3f}:d=0.025[s{i}]")
    parts.append(f"[s{i}]")
fl.append("".join(parts) + f"concat=n={len(parts)}:v=0:a=1,apad=pad_dur={END_CARD}[c]")
fl.append("[c]highpass=f=90,arnndn=m=assets/rnnoise_sh.rnnn:mix=0.85,afftdn=nf=-30,"
          "equalizer=f=220:t=q:w=1.2:g=-2,equalizer=f=3200:t=q:w=1.5:g=2.5,"
          "acompressor=threshold=-20dB:ratio=3:attack=8:release=120:makeup=2,"
          "loudnorm=I=-14:TP=-1.5:LRA=9,aresample=48000[o]")
subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", "src/in.mp4", "-filter_complex", ";".join(fl), "-map", "[o]",
                "-c:a", "pcm_s16le", "cache/voice.wav"], check=True)
print(R)
