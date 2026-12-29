import sys, json, wave, numpy as np
from faster_whisper import WhisperModel
model_id, lang, out = sys.argv[1], sys.argv[2], sys.argv[3]
w = wave.open("cache/a16.wav"); a = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32)/32768
m = WhisperModel(model_id, device="cpu", compute_type="int8", cpu_threads=4)
segs, info = m.transcribe(a, language=None if lang=="auto" else lang, word_timestamps=True, vad_filter=True, beam_size=5)
res=[]
for s in segs:
    res.append({"s":round(s.start,2),"e":round(s.end,2),"t":s.text.strip(),"w":[[round(x.start,2),round(x.end,2),x.word] for x in s.words]})
    print(f"{s.start:6.2f}-{s.end:6.2f} {s.text.strip()}", flush=True)
print("LANG", info.language, info.language_probability)
json.dump(res, open(out,"w"), ensure_ascii=False, indent=0)
