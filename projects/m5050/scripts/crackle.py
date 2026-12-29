import numpy as np, sys
SR=48000
def load(p): return np.fromfile(p,np.int16).astype(np.float32)/32768
def clicks(x):
    d=np.diff(np.diff(x))                         # 2nd difference emphasises impulses
    k=240; rms=np.sqrt(np.convolve(d**2,np.ones(k)/k,'same'))+1e-7
    return (np.abs(d)>7*rms).sum()/(len(x)/SR)    # clicks per second
if __name__=="__main__":
    x=load(sys.argv[1]); a,b=float(sys.argv[2]),float(sys.argv[3])
    print(sys.argv[1], round(clicks(x[int(a*SR):int(b*SR)]),1))
