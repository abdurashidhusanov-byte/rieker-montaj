# Find drawn-out voiced fillers ("э-э", stretched vowels): stationary voiced runs between ASR word starts.
import json, numpy as np, sys
SR=48000; HOP=0.01; N=2048
x=np.fromfile("cache/t48.raw",np.int16).astype(np.float32)/32768
d=json.load(open("cache/tim_asr.json"))
W=[(a,b,w.strip()) for s in d for a,b,w in s['w']]
win=np.hanning(N)
def feats(t0,t1):
    ts=np.arange(t0,t1,HOP); S=[];E=[]
    for t in ts:
        i=int(t*SR); f=x[i:i+N]
        if len(f)<N: f=np.pad(f,(0,N-len(f)))
        m=np.abs(np.fft.rfft(f*win))[:400]   # 0-9.4 kHz
        S.append(m/(np.linalg.norm(m)+1e-9)); E.append(20*np.log10(np.sqrt(np.mean(f**2))+1e-9))
    S=np.array(S); E=np.array(E)
    flux=np.r_[1,1-np.sum(S[1:]*S[:-1],1)]
    return ts,E,flux
out=[]
for i in range(len(W)-1):
    a,b,w=W[i]; n=W[i+1][0]
    exp=0.12+0.075*len(w)
    if n-a < exp+0.35 or n-a>6: continue
    ts,E,fl=feats(a,n)
    voiced=E>-42
    stat=(fl<0.06)&voiced
    # sustained run of stationary voiced frames
    runs=[];j=0
    while j<len(ts):
        if stat[j]:
            k=j
            while k<len(ts) and (stat[k] or (k+1<len(ts) and stat[k+1])): k+=1
            if ts[k-1]-ts[j]>=0.25: runs.append((round(ts[j],2),round(ts[k-1]+0.04,2)))
            j=k
        else: j+=1
    print(f"{w:14s} {a:7.2f} next {n:7.2f} dur {n-a:4.2f} exp {exp:4.2f} runs {runs}")
