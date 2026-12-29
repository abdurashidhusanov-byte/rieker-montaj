import numpy as np, soundfile as sf, glob, os, json
SR=8000
def load(n):
    a,sr=sf.read(f"cache/{n}.wav",dtype="float32"); return a[::2]
G={n:load(n) for n in ["g_160140","g_160523","g_161125","g_161610"]}
res={}
for c in sorted(glob.glob("cache/297A*.wav")):
    n=os.path.basename(c)[:-4]; x=load(n)
    best=(0,None,0)
    for g,y in G.items():
        L=len(x)+len(y); N=1<<int(np.ceil(np.log2(L)))
        X=np.fft.rfft(x,N); Y=np.fft.rfft(y,N)
        R=Y*np.conj(X); R/=np.abs(R)+1e-9
        r=np.fft.irfft(R,N)
        k=int(np.argmax(r)); v=r[k]; sc=v/ (np.std(r)+1e-12)
        off=k/SR if k<N//2 else (k-N)/SR
        if sc>best[0]: best=(sc,g,off)
    res[n]=best; print(n,len(x)/SR,"->",best[1],round(best[2],2),"score",round(best[0],1))
json.dump(res,open("cache/sync.json","w"))
