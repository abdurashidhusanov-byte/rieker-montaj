import cv2, json, numpy as np, subprocess
W,H=960,540
cmd=["ffmpeg","-v","error","-ss","22","-i","src/in.mp4","-t","70","-vf",f"fps=2,scale={W}:{H}","-f","rawvideo","-pix_fmt","bgr24","-"]
p=subprocess.Popen(cmd,stdout=subprocess.PIPE)
fr=cv2.CascadeClassifier(cv2.data.haarcascades+"haarcascade_frontalface_default.xml")
pr=cv2.CascadeClassifier(cv2.data.haarcascades+"haarcascade_profileface.xml")
out=[];i=0
while True:
    b=p.stdout.read(W*H*3)
    if len(b)<W*H*3: break
    img=np.frombuffer(b,np.uint8).reshape(H,W,3); g=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    det=[]
    for c,flip in ((fr,0),(pr,0),(pr,1)):
        gg=cv2.flip(g,1) if flip else g
        for (x,y,w,h) in c.detectMultiScale(gg,1.1,5,minSize=(45,45),maxSize=(160,160)):
            if flip: x=W-x-w
            det.append([x+w/2,y+h/2,w])
    t=22+i/2; i+=1
    L=[d for d in det if d[0]<W*0.45 and 80<d[1]<330]; R=[d for d in det if d[0]>W*0.55 and 60<d[1]<330]
    out.append({"t":t,"L":(np.median(L,0)*4).tolist() if L else None,"R":(np.median(R,0)*4).tolist() if R else None})
json.dump(out,open("plan/faces_raw.json","w"))
print(sum(1 for o in out if o["L"]),sum(1 for o in out if o["R"]),len(out))
for o in out[::10]: print(o)
