import json, sys, numpy as np, soundfile as sf
sys.path.insert(0,"plan"); from plan import P, OFF
FPS=25
W={}
for f in ["cache/asr_g_160140_g_1.json","cache/asr_g_161125_g_1.json"]:
    for k,v in json.load(open(f)).items(): W[k]=[(w[0],w[1]) for s in v["segs"] for w in s["w"]]
W["g_161125"]+= [(73.56,74.36),(74.36,75.62),(75.62,76.02),(76.02,76.20),(76.20,76.56),(76.56,77.46),(77.46,78.64)]
W["g_161125"]=[w for w in W["g_161125"] if not (73.79<=w[0]<=81.2 and (w[0],w[1]) not in [(73.56,74.36)] and w[1]-w[0]>3)]
EN="Okay.[261.00-261.16] Hi.[261.44-261.56] Hello.[261.96-262.40] What[262.64-262.74] do[262.74-262.86] we[262.86-263.02] need[263.02-263.18] to[263.18-263.36] do?[263.36-263.60] You[263.96-264.22] need[264.22-264.54] to[264.54-264.80] say[264.80-266.50] your[266.50-267.26] size.[267.26-267.76] We're[268.08-268.46] filming[268.46-268.76] in[268.76-268.76] Russian.[268.76-269.08] 39.[270.10-270.54] 39?[271.34-271.78] 39.[272.14-272.40] Yeah,[272.64-272.90] we[272.94-273.08] go[273.08-273.38] to[273.38-273.42] 39[273.42-273.74] if[273.74-274.04] you[274.04-274.24] want.[274.24-274.54] You[274.70-275.06] need[275.06-275.48] to[275.48-275.66] try[275.66-275.88] this[275.88-276.10] one.[276.10-276.32] You[276.54-276.98] just[276.98-277.18] need[277.18-277.30] to[277.30-277.42] try.[277.42-277.58] If[277.64-277.74] it's[277.74-277.96] gonna[277.96-278.04] fit[278.04-278.26] you,[278.26-278.56] you're[278.70-279.10] gonna[279.10-279.22] get[279.22-279.40] it[279.40-279.50] for[279.50-279.64] free.[279.64-279.88] Okay.[280.24-280.68] Yeah,[280.84-281.26] let's[281.26-281.46] go.[281.46-281.56] Yeah,[281.68-281.82] we[281.90-282.00] have[282.00-282.18] the[282.18-282.34] shop[282.34-282.70] down[282.70-282.88] here.[282.88-283.14] Let's[283.32-283.70] go.[283.70-283.76]"
import re
enw=[(float(a),float(b)) for a,b in re.findall(r"\[([\d.]+)-([\d.]+)\]",EN)]
W["g_160523"]=[w for w in W["g_160523"] if not 261<=w[0]<284]+enw
W2={}
cur=None
for line in open("cache/words2.txt"):
    if line.startswith("=="): cur=line.split()[1]; continue
    for a,b in re.findall(r"\[([\d.]+)-([\d.]+)\]",line): W2.setdefault(cur,[]).append((float(a),float(b)))
for k,v in W2.items():
    lo=min(x[0] for x in v); hi=max(x[1] for x in v)
    W[k]=[w for w in W[k] if not any(a-0.5<=w[0]<=b+0.5 for a,b in [(lo,hi)])]+v
AUD={}
def env(src):
    if src not in AUD:
        a,_=sf.read(f"cache/{src}_48.wav",dtype="float32"); AUD[src]=a
    return AUD[src]
def emin(src,t,r=0.10):
    a=env(src); h=480  # 10ms
    i0=int((t-r)*48000); i1=int((t+r)*48000)
    best=t;bv=1e9
    for i in range(max(i0,0),i1,h//2):
        v=np.sqrt(np.mean(a[i:i+h]**2)+1e-12)
        if v<bv: bv=v;best=(i+h/2)/48000
    return best
edl=[]  # (src,a,b,shot_src,piece_idx)
for pi,(src,a,b,shots,tag) in enumerate(P):
    ranges=[[a,b]]
    if src in W:
        ws=sorted([w for w in W[src] if a<=w[0]<b])
        cuts=[]
        for (s0,e0),(s1,e1) in zip(ws,ws[1:]):
            if s1-e0>0.45: cuts.append((emin(src,e0+0.14),emin(src,s1-0.13)))
        rr=[];cur=a
        for c0,c1 in cuts:
            if c1-c0>0.12: rr.append([cur,c0]);cur=c1
        rr.append([cur,b]);ranges=rr
    for r0,r1 in ranges:
        # split by shots
        bounds=[(s,g) for s,g in shots]
        for k,(s,g) in enumerate(bounds):
            g1=bounds[k+1][1] if k+1<len(bounds) else 1e9
            x0=max(r0,g);x1=min(r1,g1)
            if x1-x0>0.2: edl.append([src,x0,x1,s,pi])
# merge tiny shot fragments
i=0
while i<len(edl):
    e=edl[i]; done=False
    if e[2]-e[1]<0.6:
        for j in (i+1,i-1):
            if 0<=j<len(edl) and edl[j][4]==e[4]:
                if j==i-1 and abs(edl[j][2]-e[1])<0.03: edl[j][2]=e[2]; edl.pop(i); done=True; break
                if j==i+1 and abs(edl[j][1]-e[2])<0.03: edl[j][1]=e[1]; edl.pop(i); done=True; break
    if not done: i+=1
# quantize to frames
t=0;out=[]
for src,x0,x1,s,pi in edl:
    if out and out[-1]["src"]==src and abs(x0-out[-1]["b"])<0.05: x0=out[-1]["b"]
    n=max(1,round((x1-x0)*FPS)); out.append(dict(src=src,a=x0,b=x0+n/FPS,n=n,shot=s,piece=pi,t0=t/FPS)); t+=n
json.dump(out,open("work/edl.json","w"),indent=0)
print(len(out),"pieces",t/FPS,"s")
for e in out: print(f"{e['t0']:6.2f} {e['src']:9s} {e['a']:7.2f}-{e['b']:7.2f} {e['shot']}")
