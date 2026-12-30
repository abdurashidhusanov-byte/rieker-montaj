import json, re, numpy as np, soundfile as sf
E=json.load(open("work/edl.json")); SR=48000; XF=int(0.05*SR); H=XF//2
A={}
tot=round(sum(e["n"] for e in E)/25*SR)
y=np.zeros(tot+XF*2,np.float32)
ramp=np.sin(np.linspace(0,np.pi/2,XF))**2
for e in E:
    s=e["src"]
    if s not in A: A[s],_=sf.read(f"cache/{s}_48.wav",dtype="float32")
    n=round(e["n"]/25*SR); i=round(e["a"]*SR)-H
    x=A[s][max(i,0):i+n+XF].copy()
    if len(x)<n+XF: x=np.pad(x,(0,n+XF-len(x)))
    if s=="c3770": x*=0.45
    x[:XF]*=ramp; x[-XF:]*=ramp[::-1]
    p=round(e["t0"]*SR)
    y[p:p+n+XF]+=x
y=y[H:H+tot]
sf.write("cache/cut.wav",y,SR); print(len(y)/SR)
# word-overlap audit at every non-contiguous edge
W={}; cur=None
for line in open("cache/words2.txt"):
    if line.startswith("=="): cur=line.split()[1]; continue
    for a,b in re.findall(r"\[([\d.]+)-([\d.]+)\]",line): W.setdefault(cur,[]).append((float(a),float(b)))
EN=open("scripts/edl.py").read()
for idx,e in enumerate(E):
    pr=E[idx-1] if idx else None; nx=E[idx+1] if idx+1<len(E) else None
    for t,side in [(e["a"],"in"),(e["b"],"out")]:
        if side=="in" and pr and pr["src"]==e["src"] and abs(pr["b"]-e["a"])<0.03: continue
        if side=="out" and nx and nx["src"]==e["src"] and abs(nx["a"]-e["b"])<0.03: continue
        hit=[w for w in W.get(e["src"],[]) if w[0]+0.03<t<w[1]-0.03]
        if hit: print("WORD-CUT",side,e["src"],round(t,2),hit)
print("audit done")
