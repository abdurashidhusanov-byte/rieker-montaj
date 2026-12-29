import wave, json, glob, numpy as np, os
os.environ["HF_HUB_OFFLINE"]="1"
from faster_whisper import WhisperModel
m = WhisperModel("large-v3-turbo", device="cpu", compute_type="int8", cpu_threads=4)
res = {}
for f in sorted(glob.glob("cache/a_*.wav")):
    n = f[-8:-4]; w = wave.open(f); a = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32)/32768
    segs, info = m.transcribe(a, language=None, word_timestamps=True, vad_filter=False, beam_size=5, condition_on_previous_text=False)
    segs = list(segs)
    res[n] = dict(lang=info.language, p=round(info.language_probability,2),
                  segs=[dict(s=round(s.start,2), e=round(s.end,2), t=s.text.strip(), w=[[round(x.start,2), round(x.end,2), x.word] for x in s.words]) for s in segs])
    print(n, info.language, round(info.language_probability,2), " | ".join(f"{s.start:.1f}-{s.end:.1f} {s.text.strip()}" for s in segs), flush=True)
json.dump(res, open("cache/asr_all.json","w"), ensure_ascii=False)
