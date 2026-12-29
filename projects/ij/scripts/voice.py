import sys, subprocess, numpy as np
sys.path.insert(0, 'scripts'); from plan import SEGS, END, offsets
SR = 48000; offs, TV = offsets()
x = np.fromfile('cache/v_dfn.raw', np.int16).astype(np.float32) / 32768
out = np.zeros(int((TV + END) * SR) + SR, np.float32)
for (c, a, b), o in zip(SEGS, offs):
    s = x[int(round(a * SR)):int(round(b * SR))].copy(); f = int(0.012 * SR)
    s[:f] *= np.linspace(0, 1, f); s[-f:] *= np.linspace(1, 0, f)
    i = int(round(o * SR)); out[i:i + len(s)] += s
out = out[:int((TV + END) * SR)]
(np.clip(out, -1, 1) * 32767).astype(np.int16).tofile('cache/v_cut.raw')
af = ('highpass=f=85,adeclick,equalizer=f=230:t=q:w=1.2:g=-1.5,equalizer=f=3200:t=q:w=1.0:g=1.5,'
      'equalizer=f=9000:t=h:w=0.7:g=1.5,deesser=i=0.35,acompressor=threshold=-22dB:ratio=3:attack=8:release=120:makeup=3,'
      'loudnorm=I=-15:TP=-2:LRA=7')
subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 's16le', '-ar', '48000', '-ac', '1', '-i', 'cache/v_cut.raw',
                '-af', af, '-ar', '48000', 'work/voice.wav'], check=True)
subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', 'work/voice.wav', '-ar', '16000', '-ac', '1', 'work/voice16.wav'], check=True)
print('voice', TV, TV + END)
