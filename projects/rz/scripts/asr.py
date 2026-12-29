import sys, json, os
os.environ["HF_HUB_OFFLINE"]="1"
import soundfile as sf
from faster_whisper import WhisperModel
m=WhisperModel("large-v3",device="cpu",compute_type="int8",cpu_threads=int(sys.argv[2]) if len(sys.argv)>2 else 4)
out={}
for f in sys.argv[1].split(","):
    a,_=sf.read(f"cache/{f}.wav",dtype="float32")
    segs,info=m.transcribe(a,word_timestamps=True,vad_filter=True,beam_size=5,condition_on_previous_text=False)
    L=[]
    for s in segs:
        L.append({"s":round(s.start,2),"e":round(s.end,2),"t":s.text.strip(),"w":[[round(w.start,2),round(w.end,2),w.word] for w in s.words]})
        print(f, f"{s.start:7.2f}-{s.end:7.2f}", s.text.strip(), flush=True)
    out[f]={"lang":info.language,"segs":L}
    json.dump(out,open(f"cache/asr_{sys.argv[1][:12].replace(',','_')}.json","w"),ensure_ascii=False)
