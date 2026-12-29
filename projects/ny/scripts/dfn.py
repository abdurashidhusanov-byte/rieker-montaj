import sys, numpy as np, torch
from df.enhance import init_df, enhance
model, st, _ = init_df("/root/.cache/DeepFilterNet/DeepFilterNet3")
x = np.fromfile(sys.argv[1], np.int16).astype(np.float32) / 32768
lim = float(sys.argv[3]) if len(sys.argv) > 3 else None
y = enhance(model, st, torch.from_numpy(x)[None], atten_lim_db=lim)[0].numpy()
(np.clip(y, -1, 1) * 32767).astype(np.int16).tofile(sys.argv[2])
print("ok", len(y) / 48000)
