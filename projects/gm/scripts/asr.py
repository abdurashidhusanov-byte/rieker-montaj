import soundfile as sf, json, glob, os
from faster_whisper import WhisperModel
m=WhisperModel('large-v3-turbo',device='cpu',compute_type='int8')
out={}
for p in sorted(glob.glob('work/a16/*.wav')):
    b=os.path.basename(p)[:-4]; a,sr=sf.read(p,dtype='float32')
    if len(a)<sr: continue
    segs,info=m.transcribe(a,word_timestamps=True,beam_size=3,vad_filter=True)
    S=[dict(s=round(s.start,2),e=round(s.end,2),t=s.text.strip(),w=[[round(w.start,2),round(w.end,2),w.word.strip()] for w in s.words]) for s in segs]
    out[b]=dict(lang=info.language,p=round(info.language_probability,2),segs=S)
    print(b,info.language,'|',' '.join(s['t'] for s in S)[:300],flush=True)
    json.dump(out,open('cache/asr.json','w'),ensure_ascii=False)
