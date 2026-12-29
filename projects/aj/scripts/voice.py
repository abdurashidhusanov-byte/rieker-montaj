import sys, subprocess, numpy as np
sys.path.insert(0, 'scripts'); from plan import SEGS, END, offsets
import soundfile as sf
SR = 48000
offs, TV = offsets()
out = np.zeros(int((TV + END) * SR) + SR, np.float32)
for (c, a, b), o in zip(SEGS, offs):
    x, sr = sf.read(f'work/r_{c}.wav', dtype='float32')
    s = x[int(a * SR):int(b * SR)].copy()
    f = int(0.012 * SR); s[:f] *= np.linspace(0, 1, f); s[-f:] *= np.linspace(1, 0, f)
    i = int(round(o * SR)); out[i:i + len(s)] += s
out = out[:int((TV + END) * SR)]
(np.clip(out, -1, 1) * 32767).astype(np.int16).tofile('work/v_raw.raw')
subprocess.run(['python3', '/home/user/rieker-montaj/projects/ny/scripts/dfn.py', 'work/v_raw.raw', 'work/v_dfn.raw', '18'], check=True)
af = ('highpass=f=85,adeclick,'
      'equalizer=f=220:t=q:w=1.2:g=-2,equalizer=f=3200:t=q:w=1.0:g=2,equalizer=f=9000:t=h:w=0.7:g=1.5,'
      'deesser=i=0.35,acompressor=threshold=-22dB:ratio=3:attack=8:release=120:makeup=3,'
      'loudnorm=I=-15:TP=-2:LRA=7')
subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 's16le', '-ar', '48000', '-ac', '1', '-i', 'work/v_dfn.raw',
                '-af', af, '-ar', '48000', 'work/voice.wav'], check=True)
print('voice', TV, TV + END)
