import json, subprocess, sys
sys.path.insert(0,"plan"); from plan import OFF
E=json.load(open("work/edl.json"))
GR2="colorbalance=rs=0.035:gs=0.01:bs=-0.03:rm=0.02:bm=-0.02"
GR="eq=contrast=1.08:saturation=1.15:gamma=0.98,colorbalance=rs=0.035:gs=0.01:bs=-0.03:rm=0.02:bm=-0.02"
jobs=[]
for i,e in enumerate(E):
    d=e["n"]/25
    if e["shot"]=="G":
        src=f"src/{e['src']}.mp4"; t=e["a"]; vf=f"fps=25,crop=1035:1840,scale=1080:1920:flags=lanczos,eq=contrast=1.22:saturation=1.42:gamma=1.02:brightness=-0.01,curves=preset=medium_contrast,unsharp=5:5:0.5,{GR2}"
    else:
        c=e["shot"]; src=f"src/297A{c}.MP4"; t=e["a"]-(OFF[c] or 0)
        vf=f"transpose=2,crop=iw/1.08:ih/1.08:(iw-iw/1.08)/2:(ih-ih/1.08)*0.35,scale=1080:1920:flags=lanczos,fps=25,{GR}"
    out=f"work/sh_{i:02d}.mp4"
    jobs.append(["ffmpeg","-v","error","-y","-ss",f"{t:.3f}","-i",src,"-t",f"{d+0.2:.3f}","-an","-vf",vf,"-frames:v",str(e["n"]),"-c:v","libx264","-preset","veryfast","-crf","12","-pix_fmt","yuv420p",out])
from concurrent.futures import ThreadPoolExecutor
with ThreadPoolExecutor(3) as ex: list(ex.map(lambda j: subprocess.run(j,check=True), jobs))
open("work/shots.txt","w").write("".join(f"file 'sh_{i:02d}.mp4'\n" for i in range(len(E))))
subprocess.run("ffmpeg -v error -y -f concat -safe 0 -i work/shots.txt -c copy work/base.mp4",shell=True,check=True)
print("done")
