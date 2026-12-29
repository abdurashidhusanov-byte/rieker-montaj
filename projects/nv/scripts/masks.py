# BiRefNet_lite person matte for cut-out scenes: src a b -> cache/masks/<src>.npz (frames a..b at 576x1024)
import sys, subprocess, time, numpy as np, torch
from transformers import AutoModelForImageSegmentation
torch.set_num_threads(8)
m = AutoModelForImageSegmentation.from_pretrained("ZhengPeng7/BiRefNet_lite", trust_remote_code=True).eval()
MEAN = torch.tensor([0.485, 0.456, 0.406])[:, None, None]; STD = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
W, H = 448, 800
for job in sys.argv[1:]:
    src, a, b = job.split(":"); a, b = float(a), float(b); f0 = round(a * 25)
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-ss", f"{f0/25:.3f}", "-i", f"src/{src}.mp4", "-t", f"{b-a:.3f}", "-vf", f"transpose=1,scale={W}:{H}:flags=area",
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    out = []; t = time.time()
    while True:
        buf = p.stdout.read(W * H * 3)
        if len(buf) < W * H * 3: break
        x = torch.from_numpy(np.frombuffer(buf, np.uint8).reshape(H, W, 3).copy()).permute(2, 0, 1).float() / 255
        with torch.no_grad(): pr = m(((x - MEAN) / STD)[None])[-1].sigmoid()[0, 0].numpy()
        out.append((pr * 255).astype(np.uint8))
        if len(out) % 10 == 0: print(src, len(out), round(time.time() - t), flush=True)
    np.savez_compressed(f"cache/masks/{src}_{a:.2f}.npz", f0=f0, m=np.stack(out))
    print("done", src, len(out), flush=True)
