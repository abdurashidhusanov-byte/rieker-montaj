import wave, numpy as np
from faster_whisper import WhisperModel
w=wave.open("cache/a16.wav"); a=np.frombuffer(w.readframes(w.getnframes()),np.int16).astype(np.float32)/32768
m=WhisperModel("large-v3",device="cpu",compute_type="int8",cpu_threads=4)
for s,e in [(26.4,29.4),(37.0,42.7),(43.6,51.9),(52.6,64.3),(64.8,74.1),(74.2,82.2),(82.6,90.3)]:
    segs,_=m.transcribe(a[int(s*16000):int(e*16000)],language="ru",beam_size=5,word_timestamps=True)
    for x in segs:
        print(f"[{s}] "+" ".join(f"{q.word.strip()}({s+q.start:.2f})" for q in x.words),flush=True)
