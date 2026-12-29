import sys, os, re, subprocess, numpy as np
sys.path.insert(0, 'scripts'); from plan import VOICE, TV, END
SR = 48000
def lufs(path):
    r = subprocess.run(['ffmpeg', '-f', 's16le', '-ar', '48000', '-ac', '1', '-i', path, '-af', 'ebur128', '-f', 'null', '-'], capture_output=True, text=True).stderr
    return float(re.findall(r'I:\s+(-?[\d.]+) LUFS', r)[-1])
out = np.zeros(int((TV + END) * SR) + SR, np.float32)
for c, a, b, o in VOICE:
    key = f'{c}_{a:.2f}'; pa, pb = a - 0.3, b + 0.3
    if not os.path.exists(f'cache/d_{key}.raw'):
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-ss', f'{pa:.3f}', '-t', f'{pb - pa:.3f}', '-i', f'src/IMG_{c}.MOV', '-map', '0:a:0',
                        '-ac', '1', '-ar', '48000', '-f', 's16le', f'cache/v_{key}.raw'], check=True)
        subprocess.run(['python3', '/home/user/rieker-montaj/projects/ny/scripts/dfn.py', f'cache/v_{key}.raw', f'cache/d_{key}.raw', '22'], check=True, capture_output=True)
    g = -37.0 - lufs(f'cache/d_{key}.raw'); print(key, 'gain', round(g, 1))
    x = np.fromfile(f'cache/d_{key}.raw', np.int16).astype(np.float32) / 32768 * 10 ** (g / 20)
    s = x[int(0.3 * SR):int((0.3 + b - a) * SR)].copy()
    fi = int(0.04 * SR); fo = int((0.45 if c == '0360' else 0.08) * SR)
    s[:fi] *= np.linspace(0, 1, fi); s[-fo:] *= np.linspace(1, 0, fo) ** 1.5
    i = int(round(o * SR)); out[i:i + len(s)] += s
out = out[:int((TV + END) * SR)]
(np.clip(out, -1, 1) * 32767).astype(np.int16).tofile('cache/v_cut.raw')
af = ('highpass=f=90,adeclick,equalizer=f=250:t=q:w=1.2:g=-2,equalizer=f=3000:t=q:w=1.0:g=2,'
      'equalizer=f=9000:t=h:w=0.7:g=1.5,deesser=i=0.3,acompressor=threshold=-24dB:ratio=3:attack=8:release=150:makeup=4,loudnorm=I=-15:TP=-2:LRA=7')
subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 's16le', '-ar', '48000', '-ac', '1', '-i', 'cache/v_cut.raw', '-af', af, '-ar', '48000', 'work/voice.wav'], check=True)
print('voice ok')
