# energy-based refine of scene in/out points around ASR first/last word
import json, numpy as np
SR=48000; HOP,WIN=0.01,0.03
d=json.load(open("cache/asr.json"))
SC=[("2816",None,8.38),("2817",None,10.94),("2819",None,13.08),("2823",None,6.0),("2826",None,6.18),("2827",None,5.64),("2831",None,9.54),("2832",None,7.24)]
for n,_,last in SC:
    x=np.fromfile(f"cache/a_{n}.raw",np.int16).astype(np.float32)/32768; x=x-np.convolve(x,np.ones(480)/480,"same")
    ts=np.arange(0,len(x)/SR-0.05,HOP); e=np.array([20*np.log10(np.sqrt(np.mean(x[int(t*SR):int((t+WIN)*SR)]**2))+1e-9) for t in ts])
    th=np.percentile(e,8)+12
    w0=d[n]["segs"][0]["w"][0]; first=w0[1]-0.25 if w0[1]-w0[0]>0.6 else w0[0]
    # onset: scan back from first word until energy below th for 0.15 s
    i=int(first/HOP)
    while i>0 and not all(e[max(0,i-15):i]<th): i-=1
    on=ts[i]
    j=int(last/HOP)
    while j<len(e)-1 and not all(e[j:j+15]<th): j+=1
    off=ts[j]
    print(n,"th",round(th,1),"first",first,"on",round(on,2),"-> a",round(max(0,on-0.10),2),"| last",last,"off",round(off,2),"-> b",round(off+0.15,2))
