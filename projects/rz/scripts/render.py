import json, sys, subprocess, numpy as np, math
from PIL import Image, ImageDraw, ImageFont, ImageFilter
sys.path.insert(0,"plan"); from plan import SUB, P, END_CARD
W,H,FPS=1080,1920,25
E=json.load(open("work/edl.json")); NV=sum(e["n"] for e in E)
FD="/usr/share/fonts/opentype/inter/"
def font(n,s): return ImageFont.truetype(FD+n,s)
RED=(226,16,36); WHITE=(255,255,255)
def g2o(src,g,start=True):
    best=None
    for e in E:
        if e["src"]!=src: continue
        if e["a"]-0.001<=g<=e["b"]+0.001: return e["t0"]+(g-e["a"])
        if start and e["a"]>g and (best is None or e["a"]<best[0]): best=(e["a"],e["t0"])
        if not start and e["b"]<g: best=(0,e["t0"]+e["n"]/FPS)
    return best[1] if best else None
def ease(x): x=min(max(x,0),1); return 1-(1-x)**3
def spring(x):
    x=min(max(x,0),1); return 1-math.exp(-6*x)*math.cos(9*x)
# ---------- subtitle sprites
F1=font("Inter-BlackItalic.otf",74)
def wrap(words,maxw):
    lines=[[]]
    for w in words:
        t=" ".join(lines[-1]+[w])
        if lines[-1] and F1.getlength(t)>maxw: lines.append([w])
        else: lines[-1].append(w)
    return lines
FT=font("Inter-Bold.otf",46)
def sub_sprite(text,keys,tr=None):
    words=text.split(); lines=wrap(words,860)
    lh=96; pad=40; th=70 if tr else 0
    im=Image.new("RGBA",(W,len(lines)*lh+2*pad+th),(0,0,0,0)); d=ImageDraw.Draw(im)
    sh=Image.new("RGBA",im.size,(0,0,0,0)); ds=ImageDraw.Draw(sh)
    for li,ln in enumerate(lines):
        tw=F1.getlength(" ".join(ln)); x=(W-tw)/2; y=pad+li*lh
        for w in ln:
            ww=F1.getlength(w); key=any(k.strip(",.!?").lower() in w.lower().strip(",.!?—") and k for k in keys)
            if key:
                d.rounded_rectangle([x-14,y-6,x+ww+14,y+86],radius=14,fill=RED)
            ds.text((x+4,y+6),w,font=F1,fill=(0,0,0,160))
            d.text((x,y),w,font=F1,fill=WHITE,stroke_width=0 if key else 5,stroke_fill=(0,0,0,255))
            x+=ww+F1.getlength(" ")
    if tr:
        y=pad+len(lines)*lh+6; tw=FT.getlength(tr)
        d.rounded_rectangle([(W-tw)/2-18,y-6,(W+tw)/2+18,y+58],radius=12,fill=(0,0,0,150))
        d.text(((W-tw)/2,y),tr,font=FT,fill=(255,222,60))
    sh=sh.filter(ImageFilter.GaussianBlur(6))
    return Image.alpha_composite(sh,im)
SUBS=[]
for src,a,b,t,k,tr in SUB:
    o0=g2o(src,a,True); o1=g2o(src,b,False)
    if o0 is None or o1 is None or o1<=o0: print("skip",t); continue
    SUBS.append([o0-0.06,o1,sub_sprite(t,k,tr)])
SUBS.sort(key=lambda s:s[0])
for i in range(len(SUBS)-1):   # no overlap, hold until next if gap small
    if SUBS[i+1][0]-SUBS[i][1]<0.35: SUBS[i][1]=SUBS[i+1][0]
# ---------- hook
def hook_sprite():
    im=Image.new("RGBA",(W,420),(0,0,0,0)); d=ImageDraw.Draw(im)
    f=font("Inter-BlackItalic.otf",44); t="РОЗЫГРЫШ RIEKER"; tw=f.getlength(t)
    tag=Image.new("RGBA",(int(tw)+60,80),(0,0,0,0)); dt=ImageDraw.Draw(tag)
    dt.rounded_rectangle([0,0,tag.width-1,79],radius=18,fill=RED); dt.text((30,12),t,font=f,fill=WHITE)
    tag=tag.rotate(3,expand=True,resample=Image.BICUBIC); im.alpha_composite(tag,((W-tag.width)//2,0))
    f2=font("Inter-BlackItalic.otf",94)
    for i,(t,c) in enumerate([("УГАДАЙ РАЗМЕР —",WHITE),("ОБУВЬ ТВОЯ",(255,214,0))]):
        tw=f2.getlength(t); x=(W-tw)/2; y=118+i*112
        d.text((x+5,y+7),t,font=f2,fill=(0,0,0,150))
        d.text((x,y),t,font=f2,fill=c,stroke_width=6,stroke_fill=(0,0,0))
    return im
HOOK=hook_sprite()
# ---------- 39 badge
def badge():
    s=230; im=Image.new("RGBA",(s+40,s+120),(0,0,0,0)); d=ImageDraw.Draw(im)
    d.ellipse([20,20,20+s,20+s],fill=RED,outline=WHITE,width=10)
    f=font("Inter-Black.otf",120); tw=f.getlength("39"); d.text((20+(s-tw)/2,20+s/2-78),"39",font=f,fill=WHITE)
    f2=font("Inter-BlackItalic.otf",44); t="УГАДАЛА!"; tw=f2.getlength(t)
    d.text(((s+40-tw)/2,s+40),t,font=f2,fill=WHITE,stroke_width=5,stroke_fill=(0,0,0))
    return im
BADGE=badge()
win=[p for p in P if p[4]=="win39"][0]; B0=g2o(win[0],270.10); B1=B0+3.0
# ---------- end card
LOGO=Image.open("plan/rieker_mark_white.png").convert("RGBA")
def endcard(t,last):
    p=t/END_CARD
    bg=Image.fromarray(last).filter(ImageFilter.GaussianBlur(18)) if last is not None else Image.new("RGB",(W,H))
    bg=bg.convert("RGBA"); ov=Image.new("RGBA",(W,H),RED+(int(225*ease(t/0.4)),)); bg.alpha_composite(ov)
    d=ImageDraw.Draw(bg)
    k=spring(t/0.7); L=LOGO.resize((int(380*k)+1,int(380*k)+1)); bg.alpha_composite(L,((W-L.width)//2,560+(380-L.height)//2))
    f=font("Inter-BlackItalic.otf",78); f2=font("Inter-Bold.otf",48)
    a=int(255*ease((t-0.35)/0.4))
    for i,(tx,ff,y) in enumerate([("Следующий розыгрыш",f,1030),("уже скоро",f,1120),("Подпишитесь на наш Instagram",f2,1260)]):
        tw=ff.getlength(tx); dy=int(30*(1-ease((t-0.35-0.1*i)/0.4)))
        lay=Image.new("RGBA",(W,H),(0,0,0,0)); ImageDraw.Draw(lay).text(((W-tw)/2,y+dy),tx,font=ff,fill=WHITE+(a,))
        bg.alpha_composite(lay)
    return np.array(bg.convert("RGB"))
# ---------- main loop
t0f=int(sys.argv[1]) if len(sys.argv)>1 else 0
dec=subprocess.Popen(["ffmpeg","-v","error","-i","work/base.mp4","-f","rawvideo","-pix_fmt","rgb24","-"],stdout=subprocess.PIPE)
NE=round(END_CARD*FPS)
enc=subprocess.Popen(["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s",f"{W}x{H}","-r","25","-i","-","-c:v","libx264","-preset","medium","-crf","14","-pix_fmt","yuv420p","work/ov.mp4"],stdin=subprocess.PIPE)
last=None
for fi in range(NV+NE):
    t=fi/FPS
    if fi<NV:
        fr=np.frombuffer(dec.stdout.read(W*H*3),np.uint8).reshape(H,W,3); last=fr
        im=Image.fromarray(fr).convert("RGBA")
        # light bottom gradient for readability
        if fi==0 or not hasattr(sys,"_g"):
            g=np.zeros((H,W,4),np.uint8); yy=np.arange(H)
            al=np.clip((yy-1200)/500,0,1)*110; g[...,3]=al[:,None].astype(np.uint8); sys._g=Image.fromarray(g)
        im.alpha_composite(sys._g)
        if t<4.2:
            a=1 if t<3.8 else 1-(t-3.8)/0.4
            k=1
            hs=HOOK if k>=0.999 else HOOK.resize((W,int(420*max(k,0.05))))
            if a<1: hs=hs.copy(); hs.putalpha(Image.eval(hs.getchannel("A"),lambda v:int(v*a)))
            im.alpha_composite(hs,(0,250+(420-hs.height)//2))
        for s0,s1,sp in SUBS:
            if s0<=t<s1:
                k=ease((t-s0)/0.16); sc=0.88+0.12*k
                spr=sp.resize((int(sp.width*sc),int(sp.height*sc))) if sc<0.999 else sp
                if k<1: spr=spr.copy(); spr.putalpha(Image.eval(spr.getchannel("A"),lambda v:int(v*k)))
                y=min(1470-spr.height//2,1640-spr.height)+int(14*(1-k))
                im.alpha_composite(spr,((W-spr.width)//2,y)); break
        if B0<=t<B1:
            k=spring((t-B0)/0.55); a=1 if t<B1-0.3 else (B1-t)/0.3
            b=BADGE.resize((max(1,int(BADGE.width*k)),max(1,int(BADGE.height*k))))
            if a<1: b=b.copy(); b.putalpha(Image.eval(b.getchannel("A"),lambda v:int(v*a)))
            im.alpha_composite(b,((W-b.width)//2,225+(BADGE.height-b.height)//2))
        out=np.array(im.convert("RGB"))
    else:
        out=endcard((fi-NV)/FPS,last)
    enc.stdin.write(out.tobytes())
    if fi%200==0: print(fi,flush=True)
enc.stdin.close(); enc.wait(); print("done",NV,NE)
