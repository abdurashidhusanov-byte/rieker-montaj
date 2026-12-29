import json, numpy as np, soundfile as sf
E=json.load(open("work/edl.json")); SR=48000
A={}
out=[]; F=int(0.012*SR)
for e in E:
    s=e["src"]
    if s not in A: A[s],_=sf.read(f"cache/{s}_48.wav",dtype="float32")
    n=round(e["n"]/25*SR); i=round(e["a"]*SR)
    x=A[s][i:i+n].copy()
    if len(x)<n: x=np.pad(x,(0,n-len(x)))
    if s=="c3770": x*=0.5
    r=np.linspace(0,1,F); x[:F]*=r; x[-F:]*=r[::-1]
    out.append(x)
y=np.concatenate(out); sf.write("cache/cut.wav",y,SR); print(len(y)/SR)
# edge audit
k=0
for idx in range(len(E)-1):
    a,b=E[idx],E[idx+1]
    if a["src"]==b["src"] and abs(a["b"]-b["a"])<0.03: continue
    for s,t,side in [(a["src"],a["b"],"out"),(b["src"],b["a"],"in")]:
        z=A[s][int((t-0.02 if side=="out" else t)*SR):int((t if side=="out" else t+0.02)*SR)]
        db=20*np.log10(np.sqrt(np.mean(z**2))+1e-9)
        print(f"{side:3s} {s} {t:7.2f} {db:6.1f} dB")
