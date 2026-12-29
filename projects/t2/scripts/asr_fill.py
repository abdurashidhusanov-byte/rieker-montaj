import sys, json, wave, numpy as np
from faster_whisper import WhisperModel
w = wave.open("cache/tim16.wav"); a = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32)/32768
a = a[:int(146*16000)]
m = WhisperModel("large-v3-turbo", device="cpu", compute_type="int8", cpu_threads=4)
segs, _ = m.transcribe(a, language="ru", word_timestamps=True, vad_filter=False, beam_size=5,
    initial_prompt="Ээ, ну, ммм... Я, э-э, когда начинал, эм, заниматься... Э-э-э, вот.", condition_on_previous_text=False)
res=[]
for s in segs:
    res.append({"s":round(s.start,2),"e":round(s.end,2),"t":s.text.strip(),"w":[[round(x.start,2),round(x.end,2),x.word] for x in s.words]})
    print(f"{s.start:6.2f}-{s.end:6.2f} {s.text.strip()}", flush=True)
json.dump(res, open("cache/tim_fill.json","w"), ensure_ascii=False)
