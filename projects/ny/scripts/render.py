"""Rieker New Year reel renderer.
pass 1: decode each EDL piece (rotated 4K -> 1080x1920, breathing zoom, soft warm grade) into a
        disk memmap; cut-out scenes also get the BiRefNet person matte in an alpha memmap.
pass 2: festive backgrounds, kinetic type behind the person, captions, product tags, snow,
        transitions, end card -> ffmpeg.  Also writes cache/sfx_events.json for the SFX track.
usage: render.py OUT [t0 t1]   (PREV=1 skips pass 1 when cache exists)"""
import sys, json, math, subprocess, os
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont, ImageFilter
sys.path.insert(0, "plan"); from plan import CAP, TAGS, KIN, END_CARD, CUT_SCALE, INSERTS, INS_N
SEGS = json.load(open("plan/segs.json"))
FPS = 25; W, H = 1080, 1920; XF = 4; TR = 6
OUT = sys.argv[1]; RANGE = (float(sys.argv[2]), float(sys.argv[3])) if len(sys.argv) > 3 else None
GOLD1, GOLD2 = (255, 226, 150), (226, 168, 62); WHITE = (255, 255, 255); RED = (214, 18, 40)
FD = "/usr/share/fonts/opentype/inter/"
def font(n, s): return ImageFont.truetype(FD + n, int(s))
def serif(s): return ImageFont.truetype("/usr/share/fonts/truetype/freefont/FreeSerifItalic.ttf", int(s))
LOGO = Image.open("plan/rieker_logo.png").convert("RGBA")

# ---------------- timeline ----------------
segs = []; acc = 0
for i, (src, a, b, kind) in enumerate(SEGS):
    n = round((b - a) * FPS); segs.append(dict(i=i, src=src, a=a, b=b, kind=kind, o=acc, n=n)); acc += n
# scenes = runs of consecutive pieces with same src+kind
scene = 0
for i, s in enumerate(segs):
    if i and not (segs[i-1]["src"] == s["src"] and segs[i-1]["kind"] == s["kind"]): scene += 1
    s["scene"] = scene
NCUT = acc; NF = NCUT + round(END_CARD * FPS)
def seg_of(k):
    for s in segs:
        if s["o"] <= k < s["o"] + s["n"]: return s
def src2out(src, t):
    best = None
    for s in segs:
        if s["src"] == src and s["a"] - 1e-6 <= t < s["b"] + 1e-6: return s["o"] / FPS + (t - s["a"])
        if s["src"] == src:
            d = min(abs(t - s["a"]), abs(t - s["b"]))
            if best is None or d < best[0]: best = (d, s["o"] / FPS if abs(t - s["a"]) < abs(t - s["b"]) else (s["o"] + s["n"]) / FPS)
    return best[1]
def scene_range(sc):
    ss = [s for s in segs if s["scene"] == sc]; return ss[0]["o"], ss[-1]["o"] + ss[-1]["n"]
# boundaries between pieces: ("dis" same scene, "flash" new take, "reveal" same take into CUT30)
BOUND = {}
for i in range(1, len(segs)):
    p, s = segs[i-1], segs[i]
    if p["scene"] == s["scene"]: BOUND[s["o"]] = "dis"
    elif p["src"] == s["src"] and abs(p["b"] - s["a"]) < 1e-6: BOUND[s["o"]] = "reveal"
    else: BOUND[s["o"]] = "flash"

def zoom(to): return 1.035 + 0.03 * (0.5 - 0.5 * math.cos(2 * math.pi * to / 18))
# ---------------- grade: soft, slightly warm, natural reds ----------------
x = np.arange(256) / 255.0
base = 0.02 + x * 0.965 + 0.03 * np.sin(np.pi * x) * (x - 0.5) * 2
base = np.where(base > 0.86, 0.86 + (base - 0.86) * 0.75, base)
LUT = (np.stack([np.clip(base * 1.012 + 0.004, 0, 1), np.clip(base, 0, 1), np.clip(base * 0.975, 0, 1)], 1) * 255).astype(np.uint8)
HUE = np.arange(180); SATM = np.ones(180, np.float32) * 0.97
SATM -= 0.07 * np.clip(1 - np.abs(HUE - 10) / 7, 0, 1)        # calm red-orange skin cast only
def grade(img):
    out = np.empty_like(img)
    for c in range(3): out[..., c] = LUT[img[..., c], c]
    hsv = cv2.cvtColor(out, cv2.COLOR_RGB2HSV)
    hsv[..., 1] = np.clip(hsv[..., 1].astype(np.float32) * SATM[hsv[..., 0]], 0, 255).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
yy, xx = np.mgrid[0:H, 0:W]
VIG = (1 - 0.13 * np.clip(((xx - W/2)**2 / (W*0.62)**2 + (yy - H/2)**2 / (H*0.60)**2) - 0.35, 0, 1) ** 1.3).astype(np.float32)[..., None]

# ---------------- pass 1 ----------------
os.makedirs("cache", exist_ok=True)
PL = np.lib.format.open_memmap("cache/plate.npy", "w+", np.uint8, (NCUT, H, W, 3)) \
    if not os.environ.get("PREV") else np.load("cache/plate.npy", mmap_mode="r")
AL = np.lib.format.open_memmap("cache/alpha.npy", "w+", np.uint8, (NCUT, H, W)) \
    if not os.environ.get("PREV") else np.load("cache/alpha.npy", mmap_mode="r")
DW, DH = 1160, 2062
AONLY = os.environ.get("ALPHA_ONLY")
if AONLY:
    PL = np.load("cache/plate.npy", mmap_mode="r"); AL = np.load("cache/alpha.npy", mmap_mode="r+")
def crop_M(to):
    z = zoom(to / FPS); cw = W * (DW / W) / z; chh = cw * H / W
    x0 = (DW - cw) / 2; y0 = (DH - chh) * 0.45
    return np.float32([[W / cw, 0, -x0 * W / cw], [0, H / chh, -y0 * H / chh]])
if not os.environ.get("PREV") or AONLY:
    MASK = {}
    for s in segs:
        if s["kind"].startswith("CUT") and s["src"] not in MASK and os.path.exists(f"cache/masks/{s['src']}.npz"):
            z = np.load(f"cache/masks/{s['src']}.npz"); MASK[s["src"]] = (int(z["f0"]), z["m"])
    for s in segs:
        f0 = round(s["a"] * FPS); cut = s["kind"].startswith("CUT")
        if AONLY and not cut: continue
        if not AONLY:
            p = subprocess.Popen(["ffmpeg", "-v", "error", "-ss", f"{f0 / FPS:.3f}", "-i", f"src/{s['src']}.mp4", "-vf",
                                  f"transpose=1,scale={DW}:{DH}:flags=area", "-frames:v", str(s["n"]), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                                 stdout=subprocess.PIPE, bufsize=DW * DH * 3)
        for k in range(s["n"]):
            to = s["o"] + k; M = crop_M(to)
            if not AONLY:
                buf = p.stdout.read(DW * DH * 3)
                if len(buf) < DW * DH * 3: buf = last
                last = buf; img = np.frombuffer(buf, np.uint8).reshape(DH, DW, 3)
                PL[to] = grade(cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_AREA))
            if cut and s["src"] in MASK:
                mf0, mm = MASK[s["src"]]; mi = min(max(f0 + k - mf0, 0), len(mm) - 1)
                m = cv2.resize(mm[mi], (DW, DH), interpolation=cv2.INTER_LINEAR)
                AL[to] = cv2.warpAffine(m, M, (W, H), flags=cv2.INTER_LINEAR)
            elif not AONLY: AL[to] = 255
        if not AONLY: p.stdout.close(); p.wait()
        print("seg", s["i"], s["src"], s["n"], flush=True)
    PL.flush() if not AONLY else None; AL.flush()
print("pass1 done", NCUT, flush=True)

# ---------------- helpers ----------------
def ease(x): x = min(max(x, 0), 1); return 1 - (1 - x) ** 3
def eio(x): x = min(max(x, 0), 1); return x * x * x * (x * (6 * x - 15) + 10)
def spring(x, z=0.55, f=2.2):
    if x <= 0: return 0.0
    if x >= 1.6: return 1.0
    w = 2 * math.pi * f; wd = w * math.sqrt(1 - z * z)
    return 1 - math.exp(-z * w * x) * (math.cos(wd * x) + z * w / wd * math.sin(wd * x))
def over(dst, rgba, x0=0, y0=0):
    """alpha-composite RGBA uint8 array onto float32 RGB dst at (x0,y0), clipped"""
    h, w = rgba.shape[:2]; X0, Y0 = max(x0, 0), max(y0, 0); X1, Y1 = min(x0 + w, W), min(y0 + h, H)
    if X1 <= X0 or Y1 <= Y0: return
    sub = rgba[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0].astype(np.float32); a = sub[..., 3:4] / 255
    dst[Y0:Y1, X0:X1] = dst[Y0:Y1, X0:X1] * (1 - a) + sub[..., :3] * a

# festive backgrounds (static plates + drifting bokeh)
rng = np.random.default_rng(3)
def radial(c_in, c_out, cy=0.38, r=1.0):
    d = np.sqrt(((xx - W / 2) / W) ** 2 + ((yy - H * cy) / H * 1.2) ** 2) / r
    t = np.clip(d, 0, 1)[..., None] ** 1.2
    return (np.array(c_in, np.float32) * (1 - t) + np.array(c_out, np.float32) * t)
BG_WINE = radial((120, 22, 32), (28, 6, 10), 0.36, 0.95)
BG_RED = radial((236, 40, 52), (120, 8, 18), 0.34, 0.9)
BOKEH = []
for k in range(26):
    r = rng.uniform(18, 70); BOKEH.append(dict(x=rng.uniform(0, W), y=rng.uniform(120, 1250), r=r, a=rng.uniform(0.10, 0.30),
                                               vx=rng.uniform(-6, 6), vy=rng.uniform(-10, -3), ph=rng.uniform(0, 6.3),
                                               col=[(255, 214, 140), (255, 236, 200), (255, 180, 120)][k % 3]))
def bokeh_layer(t, gain=1.0):
    lay = np.zeros((H // 2, W // 2, 3), np.float32)
    for b in BOKEH:
        x = (b["x"] + b["vx"] * t) % W; y = (b["y"] + b["vy"] * t) % 1300
        a = b["a"] * gain * (0.75 + 0.25 * math.sin(1.3 * t + b["ph"]))
        cv2.circle(lay, (int(x / 2), int(y / 2)), int(b["r"] / 2), tuple(c * a for c in b["col"]), -1, cv2.LINE_AA)
    lay = cv2.GaussianBlur(lay, (0, 0), 3)
    return cv2.resize(lay, (W, H), interpolation=cv2.INTER_LINEAR)
RAYS_A = np.arctan2(yy - H * 0.33, xx - W / 2)
def rays(t):
    v = 0.5 + 0.5 * np.cos(14 * (RAYS_A + 0.12 * t))
    return (np.clip(v, 0, 1) ** 6 * 0.18)[..., None].astype(np.float32)
# snow
SNOW = [dict(x=rng.uniform(0, W), y=rng.uniform(-H, H), r=rng.uniform(2, 7) * (2.2 if k % 9 == 0 else 1), v=rng.uniform(60, 150),
             sw=rng.uniform(10, 40), ph=rng.uniform(0, 6.3), a=rng.uniform(0.35, 0.8)) for k in range(150)]
def snow(dst, t, dens=1.0):
    lay = np.zeros((H // 2, W // 2), np.float32)
    for k, f in enumerate(SNOW):
        if k > len(SNOW) * dens: break
        y = (f["y"] + f["v"] * t) % (H + 40) - 20; x = (f["x"] + f["sw"] * math.sin(0.9 * t + f["ph"])) % W
        cv2.circle(lay, (int(x / 2), int(y / 2)), max(1, int(f["r"] / 2)), f["a"], -1, cv2.LINE_AA)
    lay = cv2.GaussianBlur(lay, (0, 0), 1.2); lay = cv2.resize(lay, (W, H))[..., None]
    dst[:] = dst * (1 - lay * 0.85) + 255 * lay * 0.85

# ---------------- text rendering ----------------
_cache = {}
def text_img(txt, fnt, fill, grad=None, stroke=0, shadow=0.55, track=0):
    key = (txt, fnt.path, fnt.size, fill, grad, stroke, shadow)
    if key in _cache: return _cache[key]
    bb = fnt.getbbox(txt, stroke_width=stroke); tw, th = bb[2] - bb[0], bb[3] - bb[1]
    pad = int(fnt.size * 0.35) + 10; w, h = tw + 2 * pad, th + 2 * pad
    mask = Image.new("L", (w, h), 0); ImageDraw.Draw(mask).text((pad - bb[0], pad - bb[1]), txt, font=fnt, fill=255, stroke_width=stroke, stroke_fill=255)
    if grad:
        g = np.linspace(0, 1, h)[:, None, None]; col = np.array(grad[0]) * (1 - g) + np.array(grad[1]) * g
        col = np.broadcast_to(col, (h, w, 3))
    else: col = np.broadcast_to(np.array(fill, np.float32), (h, w, 3))
    m = np.asarray(mask, np.float32) / 255
    out = np.zeros((h, w, 4), np.float32)
    if shadow:
        sh = cv2.GaussianBlur(m, (0, 0), fnt.size * 0.08 + 2); sh = np.roll(sh, int(fnt.size * 0.05) + 2, 0)
        out[..., 3] = sh * shadow * 255
    a = m[..., None]
    out[..., :3] = col * a + out[..., :3] * (1 - a)
    out[..., 3] = np.maximum(out[..., 3] * (1 - m), 0) + m * 255
    res = out.clip(0, 255).astype(np.uint8); _cache[key] = res; return res
def place(dst, rgba, cx, cy, scale=1.0, alpha=1.0, blur=0):
    im = rgba
    if scale != 1.0: im = cv2.resize(im, (max(1, int(im.shape[1] * scale)), max(1, int(im.shape[0] * scale))), interpolation=cv2.INTER_LINEAR)
    if blur > 0.6: im = cv2.GaussianBlur(im, (0, 0), blur)
    if alpha < 1: im = im.copy(); im[..., 3] = (im[..., 3] * alpha).astype(np.uint8)
    over(dst, im, int(cx - im.shape[1] / 2), int(cy - im.shape[0] / 2))

STY = {"s": (lambda: font("Inter-SemiBold.otf", 50), WHITE, None), "m": (lambda: font("Inter-Bold.otf", 64), WHITE, None),
       "B": (lambda: font("InterDisplay-Black.otf", 168), WHITE, None), "b": (lambda: font("InterDisplay-Black.otf", 150), None, (GOLD1, GOLD2)),
       "X": (lambda: font("InterDisplay-Black.otf", 360), WHITE, None)}
def fit(txt, sty):
    f, fill, grad = STY[sty]; fn = f()
    while fn.getlength(txt) > 980 and fn.size > 40: fn = fn.font_variant(size=int(fn.size * 0.94))
    return text_img(txt, fn, fill, grad, shadow=0.5 if sty in "sm" else 0.42)
SFX = []
def kinetic(dst, t, src):
    """kinetic pages for the current cut-out scene (drawn behind the person)"""
    for ksrc, a, b, items in KIN:
        if ksrc != src: continue
        ta, tb = src2out(src, a), src2out(src, b)
        if not (ta - 0.05 <= t < tb + 0.3): continue
        out_k = ease((t - (tb - 0.22)) / 0.22) if t > tb - 0.22 else 0
        for txt, ti, sty, cx, cy in items:
            to = src2out(src, ti) - 0.06
            if to < 0.1: to -= 0.4          # hook: first words already on screen at frame 0
            if t < to: continue
            u = (t - to) / 0.5
            if sty == "L":
                s = spring(u, 0.5, 2.0); lg = LOGO.resize((230, 230), Image.LANCZOS)
                glow = np.zeros((300, 300, 4), np.uint8); cv2.circle(glow, (150, 150), 110, (255, 214, 140, 120), -1, cv2.LINE_AA)
                glow = cv2.GaussianBlur(glow, (0, 0), 22)
                place(dst, glow, cx, cy - 30 * out_k, 0.6 + 0.4 * s, (1 - out_k))
                place(dst, np.asarray(lg), cx, cy - 30 * out_k, max(0.05, s), (1 - out_k))
                continue
            im = fit(txt, sty)
            if sty in "BbX":
                s = spring(u, 0.48 if sty == "X" else 0.55, 2.0)
                sc = (0.55 + 0.45 * s) if sty != "X" else (0.35 + 0.65 * s)
                place(dst, im, cx, cy + 40 * (1 - ease(u)) - 50 * out_k, sc, min(1, u * 3) * (1 - out_k), blur=6 * (1 - ease(u * 1.4)))
            else:
                e = ease(u * 1.2)
                place(dst, im, cx, cy + 34 * (1 - e) - 50 * out_k, 1.0, e * (1 - out_k), blur=4 * (1 - e))
def burst(dst, t, t0, cx, cy, col=(255, 230, 170)):
    u = (t - t0) / 0.7
    if not 0 <= u <= 1: return
    r = 120 + 520 * ease(u); a = (1 - u) ** 1.5
    lay = np.zeros((H, W), np.uint8); cv2.circle(lay, (int(cx), int(cy)), int(r), 255, max(2, int(10 * (1 - u))), cv2.LINE_AA)
    for k in range(14):
        ang = k / 14 * 2 * math.pi + 0.3; r0 = r * 0.75; r1 = r * 0.95
        cv2.line(lay, (int(cx + r0 * math.cos(ang)), int(cy + r0 * math.sin(ang))), (int(cx + r1 * math.cos(ang)), int(cy + r1 * math.sin(ang))), 255, 5, cv2.LINE_AA)
    m = (cv2.GaussianBlur(lay, (0, 0), 1.5).astype(np.float32) / 255 * a)[..., None]
    dst[:] = dst * (1 - m) + np.array(col, np.float32) * m

# captions on real footage: karaoke lead + main word, centre y≈1560 (over the coat, below the boxes)
def caption(dst, t):
    for gi, (src, words, main, mt) in enumerate(CAP):
        t0 = src2out(src, (words[0][1] if words else mt)) - 0.12
        nxt = [c for c in CAP[gi + 1:] if c[0] == src]
        sc = seg_of(min(int(t0 * FPS) + 1, NCUT - 1))["scene"]; s0, s1 = scene_range(sc)
        t1 = (src2out(src, (nxt[0][1][0][1] if nxt[0][1] else nxt[0][3])) - 0.14) if nxt else s1 / FPS - 0.12
        t1 = min(t1, s1 / FPS - 0.10)
        if not (t0 <= t < t1 + 0.2): continue
        a_in = ease((t - t0) / 0.3); a_out = 1 - ease((t - t1) / 0.2)
        al = a_in * a_out
        if al <= 0.01: continue
        fl = font("Inter-SemiBold.otf", 46); fm = font("InterDisplay-Black.otf", 104)
        ml = main
        while fm.getlength(ml) > 960 and fm.size > 60: fm = fm.font_variant(size=int(fm.size * 0.94))
        # lead line(s)
        lines, cur = [], []
        for wd, wt in words:
            test = " ".join(x for x, _ in cur + [(wd, wt)])
            if cur and fl.getlength(test) > 860: lines.append(cur); cur = []
            cur.append((wd, wt))
        if cur: lines.append(cur)
        lh = 58; mh = fm.size * 1.0
        mlines = [ml] if fm.getlength(ml) <= 960 else ml.split(" ", 1)
        tot = len(lines) * lh + len(mlines) * mh + (14 if lines else 0)
        y = 1560 - 75 * card_alpha(t) - tot / 2 + 20 * (1 - a_in)
        for ln in lines:
            full = " ".join(x for x, _ in ln); x0 = W / 2 - fl.getlength(full) / 2
            for wd, wt in ln:
                lit = src2out(src, wt) - 0.08 <= t
                im = text_img(wd, fl, WHITE if lit else (205, 205, 205), shadow=0.75)
                place(dst, im, x0 + fl.getlength(wd) / 2, y + lh / 2, 1.0, al * (1.0 if lit else 0.62))
                x0 += fl.getlength(wd + " ")
            y += lh
        if lines: y += 14
        tm = src2out(src, mt) - 0.08; u = (t - tm) / 0.45
        if u > 0:
            s = spring(u, 0.55, 2.2)
            for k, mline in enumerate(mlines):
                im = text_img(mline, fm, None, (GOLD1, GOLD2), shadow=0.7)
                place(dst, im, W / 2, y + mh / 2 + 16 * (1 - s), 0.82 + 0.18 * s, al * min(1, u * 3), blur=3 * (1 - ease(u * 1.5)))
                y += mh
def tags(dst, t):
    for src, ti, num, name, xr, y in TAGS:
        to = src2out(src, ti) - 0.06
        sc = seg_of(min(int(to * FPS) + 1, NCUT - 1))["scene"]; s0, s1 = scene_range(sc)
        if not (to <= t < s1 / FPS): continue
        if src == "2819":     # mini / big pills above the two boxes
            cx, cy = (330, 905) if name == "мини" else (660, 880)
            s = spring((t - to) / 0.5, 0.5, 2.2); a_out = 1 - ease((t - (s1 / FPS - 0.25)) / 0.2)
            if t > src2out("2819", 3.82) + 1.4: a_out = min(a_out, 1 - ease((t - src2out("2819", 3.82) - 1.4) / 0.25))
            pill(dst, name, cx, cy - 20 * (1 - s), s, a_out); continue
        u = (t - to) / 0.55; s = spring(u, 0.55, 2.0); a_out = 1 - ease((t - (s1 / FPS - 0.25)) / 0.2)
        badge(dst, num, name, xr + 260 * (1 - s), y, a_out * min(1, u * 3) * (1 - card_alpha(t)))
def pill(dst, txt, cx, cy, s, al):
    f = font("Inter-ExtraBold.otf", 42); tw = f.getlength(txt); w, h = int(tw + 60), 72
    im = Image.new("RGBA", (w + 40, h + 50), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.rounded_rectangle((20, 10, 20 + w, 10 + h), h // 2, fill=(255, 236, 196, 255))
    d.polygon([(20 + w / 2 - 14, 10 + h - 2), (20 + w / 2 + 14, 10 + h - 2), (20 + w / 2, 10 + h + 22)], fill=(255, 236, 196, 255))
    d.text((20 + w / 2, 10 + h / 2 + 1), txt, font=f, fill=(150, 14, 28), anchor="mm")
    place(dst, np.asarray(im), cx, cy, max(0.05, 0.6 + 0.4 * s), al * min(1, s * 2))
def badge(dst, num, name, xr, y, al):
    if al <= 0.01: return
    fn = font("InterDisplay-Black.otf", 44); ft = font("Inter-Bold.otf", 44)
    tw = ft.getlength(name); w, h = int(tw + 140), 84
    im = Image.new("RGBA", (w + 20, h + 20), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.rounded_rectangle((10, 10, 10 + w, 10 + h), h // 2, fill=(20, 8, 10, 215), outline=(255, 214, 140, 255), width=3)
    d.ellipse((18, 18, 18 + h - 16, 18 + h - 16), fill=(255, 214, 140, 255))
    d.text((18 + (h - 16) / 2, 10 + h / 2 + 1), num, font=fn.font_variant(size=34), fill=(120, 12, 24), anchor="mm")
    d.text((10 + h + 12, 10 + h / 2 + 1), name, font=ft, fill=WHITE, anchor="lm")
    place(dst, np.asarray(im), xr - (w + 20) / 2, y, 1.0, al)

# ---------------- generated b-roll cards (product benefit) ----------------
CW, CH = 960, 540; CY = 1330
INS = []
for src, ti, path, c0 in INSERTS:
    p = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(c0), "-i", path, "-vf", f"setpts=PTS*0.5,scale={CW}:{CH}:force_original_aspect_ratio=increase,crop={CW}:{CH},fps=25",
                        "-frames:v", str(INS_N), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
    fr = np.frombuffer(p, np.uint8).reshape(-1, CH, CW, 3)
    INS.append((src, ti, fr))
_rr = np.zeros((CH, CW), np.uint8); cv2.rectangle(_rr, (0, 0), (CW - 1, CH - 1), 255, -1)
RMASK = np.zeros((CH, CW), np.uint8)
cv2.rectangle(RMASK, (36, 0), (CW - 37, CH - 1), 255, -1); cv2.rectangle(RMASK, (0, 36), (CW - 1, CH - 37), 255, -1)
for cx_, cy_ in ((36, 36), (CW - 37, 36), (36, CH - 37), (CW - 37, CH - 37)): cv2.circle(RMASK, (cx_, cy_), 36, 255, -1, cv2.LINE_AA)
BORDER = np.zeros((CH + 8, CW + 8), np.uint8)
def _rrect(img, x0, y0, x1, y1, r, col, th):
    cv2.line(img, (x0 + r, y0), (x1 - r, y0), col, th, cv2.LINE_AA); cv2.line(img, (x0 + r, y1), (x1 - r, y1), col, th, cv2.LINE_AA)
    cv2.line(img, (x0, y0 + r), (x0, y1 - r), col, th, cv2.LINE_AA); cv2.line(img, (x1, y0 + r), (x1, y1 - r), col, th, cv2.LINE_AA)
    for (cx_, cy_, a0) in ((x0 + r, y0 + r, 180), (x1 - r, y0 + r, 270), (x1 - r, y1 - r, 0), (x0 + r, y1 - r, 90)):
        cv2.ellipse(img, (cx_, cy_), (r, r), a0, 0, 90, col, th, cv2.LINE_AA)
_rrect(BORDER, 4, 4, CW + 3, CH + 3, 38, 255, 4)
GRAD = np.clip((np.arange(CH)[:, None] - CH * 0.55) / (CH * 0.45), 0, 1)[..., None].astype(np.float32) ** 1.4
def card_alpha(t):
    best = 0.0
    for src, ti, fr in INS:
        to = src2out(src, ti); te = to + len(fr) / FPS
        if to <= t < te: best = max(best, min(ease((t - to) / 0.3), 1 - ease((t - (te - 0.28)) / 0.28)))
    return best
def insert_card(dst, t):
    for src, ti, fr in INS:
        to = src2out(src, ti); te = to + len(fr) / FPS
        if not (to <= t < te): continue
        k = min(int((t - to) * FPS), len(fr) - 1)
        a_in = spring((t - to) / 0.45, 0.6, 2.0); a_out = 1 - ease((t - (te - 0.28)) / 0.28); al = min(1, a_in * 1.5) * a_out
        sc = 0.86 + 0.14 * a_in; dy = 60 * (1 - a_in) + 30 * (1 - a_out)
        img = fr[k].astype(np.float32); img = img * (1 - 0.55 * GRAD)       # darker bottom for the caption
        rgba = np.dstack([img, RMASK.astype(np.float32)]).astype(np.uint8)
        # shadow
        sh = np.zeros((CH + 120, CW + 120, 4), np.uint8); sh[60:60 + CH, 60:60 + CW, 3] = (RMASK * 0.55).astype(np.uint8)
        sh = cv2.GaussianBlur(sh, (0, 0), 22)
        place(dst, sh, W / 2, CY + 18 + dy, sc, al)
        place(dst, rgba, W / 2, CY + dy, sc, al)
        bd = np.zeros((CH + 8, CW + 8, 4), np.uint8); bd[..., 0], bd[..., 1], bd[..., 2] = 255, 214, 140; bd[..., 3] = BORDER
        place(dst, bd, W / 2, CY + dy, sc, al * 0.9)

def person(dst, k, s_person, shift_y=0):
    """composite cut-out person (plate k) scaled about the bottom centre"""
    rgb = PL[k]; a = AL[k]
    if s_person != 1.0:
        nw, nh = int(W * s_person), int(H * s_person)
        rgb = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA); a = cv2.resize(a, (nw, nh), interpolation=cv2.INTER_AREA)
    else: nw, nh = W, H
    x0 = (W - nw) // 2; y0 = H - nh + int(shift_y)
    # soft warm rim glow + contact shadow
    small = cv2.resize(a, (nw // 4, nh // 4)).astype(np.float32) / 255
    gl = cv2.resize(cv2.GaussianBlur(small, (0, 0), 6), (nw, nh))[..., None]
    rgba = np.dstack([np.full((nh, nw, 3), (255, 205, 140), np.uint8), (gl[..., 0] * 70).astype(np.uint8)]); over(dst, rgba, x0, y0)
    rgba = np.dstack([rgb, a]); over(dst, rgba, x0, y0)

def cut_bg(t, kind):
    if kind == "CUT30":
        bg = BG_RED.copy(); bg += rays(t) * 255 * np.array([1.0, 0.85, 0.6], np.float32); bg += bokeh_layer(t, 0.6)
    else:
        bg = BG_WINE.copy(); bg += bokeh_layer(t, 1.0)
    return np.clip(bg, 0, 255)

def scene_frame(k):
    """scene picture for cut frame k without captions/snow (used also for transitions)"""
    s = seg_of(k); t = k / FPS
    if s["kind"] == "REAL": return PL[k].astype(np.float32)
    src = s["src"]; s0, s1 = scene_range(s["scene"])
    dst = cut_bg(t, s["kind"]); kinetic(dst, t, src)
    sp = CUT_SCALE[src]
    if s["kind"] == "CUT30":     # reveal: store melts into red, person eases from full size to sp
        u = eio((k - s0) / (0.75 * FPS)); sp = 1.0 + (sp - 1.0) * u
        if u < 1:
            rr = 60 + 1700 * eio((k - s0) / (0.55 * FPS))
            m = np.clip((rr - np.sqrt((xx - W / 2) ** 2 + (yy - 1080) ** 2)) / 60, 0, 1)[..., None].astype(np.float32)
            dst = PL[k].astype(np.float32) * (1 - m) + dst * m
            kin = dst  # kinetic already inside dst before blend; ok for first frames (nothing shown yet)
        burst(dst, t, src2out(src, 11.78) - 0.02, W / 2, 590)
    person(dst, k, sp)
    return dst

def blend_frames(k):
    """morph-dissolve across pause cuts inside a scene"""
    s = seg_of(k); i = s["i"]
    if k - s["o"] < XF and BOUND.get(s["o"]) == "dis":
        w = 0.5 - 0.5 * (k - s["o"] + 0.5) / XF
        return scene_frame(s["o"] - 1) * w + scene_frame(k) * (1 - w) if w > 0.02 else scene_frame(k)
    e = s["o"] + s["n"]
    if e - k <= XF and BOUND.get(e) == "dis":
        w = 0.5 - 0.5 * (e - k - 0.5) / XF
        return scene_frame(k) * (1 - w) + scene_frame(e) * w if w > 0.02 else scene_frame(k)
    return scene_frame(k)

def flash(img, k):
    """warm flash + blur across take changes"""
    for b, typ in BOUND.items():
        if typ != "flash" or abs(k - b + 0.5) > TR: continue
        d = (k - b + 0.5) / TR          # -1..1
        g = (1 - abs(d)) ** 1.6
        if g > 0.05:
            sig = 22 * g; img = cv2.GaussianBlur(img, (0, 0), sig)
            img = img * (1 - 0.35 * g) + np.array((255, 236, 205), np.float32) * 0.35 * g * 1.6
            img = img + np.array((255, 214, 150), np.float32) * 0.12 * g
    return img

def end_card(t):
    dst = BG_WINE.copy() + bokeh_layer(t + 100, 1.1); dst = np.clip(dst, 0, 255)
    u = t / 0.7; s = spring(u, 0.5, 1.8)
    glow = np.zeros((560, 560, 4), np.uint8); cv2.circle(glow, (280, 280), 190, (255, 205, 130, 150), -1, cv2.LINE_AA)
    place(dst, cv2.GaussianBlur(glow, (0, 0), 40), W / 2, 640, 0.7 + 0.3 * s, min(1, u * 2))
    place(dst, np.asarray(LOGO.resize((330, 330), Image.LANCZOS)), W / 2, 640, max(0.05, s), min(1, u * 3))
    u2 = (t - 0.55) / 0.6
    if u2 > 0:
        e = ease(u2); place(dst, text_img("с наступающим", serif(78), None, (GOLD1, GOLD2), shadow=0.4), W / 2, 905 + 20 * (1 - e), 1, e)
    u3 = (t - 0.8) / 0.6
    if u3 > 0:
        e = ease(u3); place(dst, text_img("НОВЫМ ГОДОМ", font("InterDisplay-Black.otf", 104), WHITE, shadow=0.5), W / 2, 1010 + 20 * (1 - e), 1, e)
    u4 = (t - 1.15) / 0.5
    if u4 > 0:
        e = ease(u4); place(dst, text_img("подпишитесь, чтобы не пропустить", font("Inter-Medium.otf", 42), (240, 225, 215), shadow=0.4), W / 2, 1150 + 16 * (1 - e), 1, e)
        clicked = t >= 2.15
        f = font("Inter-ExtraBold.otf", 46); txt = "ВЫ ПОДПИСАНЫ ✓" if clicked else "ПОДПИСАТЬСЯ"
        if clicked: txt = "ВЫ ПОДПИСАНЫ"
        bw, bh = 520, 112
        im = Image.new("RGBA", (bw + 40, bh + 40), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
        col = (255, 255, 255, 255) if clicked else (255, 214, 140, 255)
        d.rounded_rectangle((20, 20, 20 + bw, 20 + bh), bh // 2, fill=col)
        d.text((20 + bw / 2, 20 + bh / 2 + 2), txt, font=f, fill=(130, 14, 26), anchor="mm")
        press = 1 - 0.06 * max(0, 1 - abs(t - 2.15) / 0.12)
        place(dst, np.asarray(im), W / 2, 1310 + 16 * (1 - e), press * (0.9 + 0.1 * spring(u4)), e)
        cu = (t - 1.55) / 0.55
        if cu > 0:
            cx = W / 2 + 120 + 160 * (1 - ease(cu)); cy = 1350 + 120 * (1 - ease(cu))
            hand = Image.new("RGBA", (80, 100), (0, 0, 0, 0)); dh = ImageDraw.Draw(hand)
            dh.polygon([(10, 5), (10, 78), (28, 62), (40, 92), (52, 86), (40, 57), (64, 57)], fill=(255, 255, 255, 255), outline=(40, 10, 12, 255))
            place(dst, np.asarray(hand), cx + 20, cy + 30, 1.0, min(1, cu * 3))
        if clicked: burst(dst, t, 2.15, W / 2, 1310, (255, 236, 196))
    return dst

# ---------------- SFX events (output seconds) ----------------
def sfx_events():
    ev = []
    for b, typ in BOUND.items():
        if typ == "flash": ev.append(("whoosh", b / FPS - 0.22))
        if typ == "reveal": ev.append(("shimmer", b / FPS - 0.05))
    for src, a, bb, items in KIN:
        for txt, ti, sty, cx, cy in items:
            t = src2out(src, ti) - 0.06
            if sty == "X": ev.append(("boom", t))
            elif sty == "L": ev.append(("bell", t))
            elif sty in "Bb": ev.append(("pop", t))
    for src, ti, num, name, xr, y in TAGS: ev.append(("ting", src2out(src, ti) - 0.06))
    for src, ti, path, c0 in INSERTS: ev.append(("whoosh", src2out(src, ti) - 0.25)); ev.append(("shimmer", src2out(src, ti) + 0.35))
    ev.append(("bell", NCUT / FPS + 0.05)); ev.append(("click", NCUT / FPS + 2.15)); ev.append(("shimmer", NCUT / FPS + 2.17))
    return sorted(ev, key=lambda e: e[1])
json.dump(sfx_events(), open("cache/sfx_events.json", "w"))

# ---------------- pass 2 ----------------
f0, f1 = (int(RANGE[0] * FPS), int(RANGE[1] * FPS)) if RANGE else (0, NF)
enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                        "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p", OUT], stdin=subprocess.PIPE)
CAPLOG = []
for k in range(f0, f1):
    t = k / FPS
    if k < NCUT:
        img = blend_frames(k); img = flash(img, k)
        s = seg_of(k)
        snow(img, t, 1.0 if s["kind"] != "REAL" else 0.55)
        if s["kind"] == "REAL": insert_card(img, t); caption(img, t); tags(img, t)
        # fade in from black on first frames
        if k < 3: img *= (k + 1) / 4
    else:
        img = end_card(t - NCUT / FPS); snow(img, t, 1.0)
        if k - NCUT < TR:
            g = (1 - (k - NCUT + 0.5) / TR) ** 1.6; img = img * (1 - 0.35 * g) + np.array((255, 236, 205), np.float32) * 0.5 * g
    img = img * VIG
    img += rng.normal(0, 2.0, (H // 2, W // 2, 1)).repeat(2, 0).repeat(2, 1).astype(np.float32)
    enc.stdin.write(np.clip(img, 0, 255).astype(np.uint8).tobytes())
    if k % 50 == 0: print("frame", k, NF, flush=True)
enc.stdin.close(); enc.wait()
print("done", OUT, NF / FPS)
