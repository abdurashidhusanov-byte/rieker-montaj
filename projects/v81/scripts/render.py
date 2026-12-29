"""Timur — город для пешеходов? Asphalt-panel reel renderer. usage: render.py out.mp4 [t0 t1]"""
import sys, json, math, subprocess, os
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont, ImageFilter

FPS = 25; W, H = 1080, 1920; DW, DH = 2160, 3840
PANEL_Y = 990; END = 2.6; PSC = 0.76   # paper content scale (keeps drawings in the safe zone)
OUT = sys.argv[1]
RANGE = (float(sys.argv[2]), float(sys.argv[3])) if len(sys.argv) > 3 else None
INTER = "/usr/share/fonts/opentype/inter/"
def inter(n, s): return ImageFont.truetype(INTER + n, int(s))
HAND = "/home/user/rieker-montaj/projects/nv/fonts/Caveat-700.ttf"; HAND5 = "/home/user/rieker-montaj/projects/nv/fonts/Caveat-500.ttf"
def hand(s, w=7): return ImageFont.truetype(HAND if w == 7 else HAND5, int(s))
INK = (30, 36, 48); RED = (222, 44, 44); GRN = (38, 158, 88); PAPER = (238, 234, 222)
YEL = (242, 170, 20); BLUE = (40, 110, 220); PARKC = (168, 212, 150); WATER = (176, 208, 232); YEL2 = (214, 160, 0)

def eo(t, p=3): t = min(max(t, 0), 1); return 1 - (1 - t) ** p
def sm(t): t = min(max(t, 0), 1); return t * t * (3 - 2 * t)
def spring(t, z=0.5, f=2.0):
    if t <= 0: return 0.0
    if t >= 1.8: return 1.0
    w = 2 * math.pi * f; return 1 - math.exp(-z * w * t) * math.cos(w * math.sqrt(1 - z * z) * t)

# ---------------- timeline ----------------
SEGS = json.load(open("plan/segs.json"))
segs = []; acc = 0.0
for src, a, b, m in SEGS:
    n = round((b - a) * FPS); segs.append(dict(a=a, b=b, scene=m, o=acc, n=n)); acc += n / FPS
CUT_END = acc; TOTAL = CUT_END + END; NF = round(TOTAL * FPS)
def s2o(t):
    for s in segs:
        if s["a"] - 1e-6 <= t < s["b"] + 1e-6: return s["o"] + (t - s["a"])
    best = min(segs, key=lambda s: min(abs(t - s["a"]), abs(t - s["b"])))
    return best["o"] if abs(t - best["a"]) < abs(t - best["b"]) else best["o"] + best["n"] / FPS
SCN = {}                                                   # scene -> (out start, out end)
for s in segs:
    a, b = SCN.get(s["scene"], (s["o"], s["o"]))
    SCN[s["scene"]] = (min(a, s["o"]), max(b, s["o"] + s["n"] / FPS))
def scene_at(to):
    for s in segs:
        if s["o"] <= to < s["o"] + s["n"] / FPS: return s["scene"]
    return "END"

# ---------------- views ----------------
def breath(to): return 1.0 + 0.035 * (0.5 - 0.5 * math.cos(2 * math.pi * to / 16))
FULLV = dict(s=W / DW * 1.03, cx=0.5, cy=0.5, oy=960)
CLOSEV = dict(s=W / DW * 1.85, cx=0.30, cy=0.49, oy=960)
SPLITV = {k: 1 for k in ("P_A", "P_B", "P_C", "P_D", "P_E", "P_F")}
VK = {
    "P_A": [(12.0, 1.62, 0.30, 0.47), (19.5, 1.74, 0.30, 0.465)],
    "P_B": [(20.5, 1.74, 0.30, 0.465), (31.0, 1.62, 0.30, 0.47)],
    "P_C": [(30.0, 1.62, 0.30, 0.47), (39.5, 1.76, 0.30, 0.465)],
    "P_D": [(38.5, 1.76, 0.30, 0.465), (48.0, 1.62, 0.30, 0.47)],
    "P_E": [(47.0, 1.62, 0.30, 0.47), (59.5, 1.76, 0.30, 0.465)],
    "P_F": [(58.5, 1.76, 0.30, 0.465), (66.0, 1.66, 0.30, 0.47)],
}
FEETV = dict(s=W / DW * 1.9, cx=0.42, cy=0.728, oy=960)
def o2s(to):
    for s in segs:
        if s["o"] <= to < s["o"] + s["n"] / FPS: return s["a"] + (to - s["o"])
    if to < 0: return segs[0]["a"]
    best = min(segs, key=lambda s: min(abs(to - s["o"]), abs(to - s["o"] - s["n"] / FPS)))
    return best["a"] if to < best["o"] else best["b"]
def kf(scene, st):
    K = VK[scene]; cur = K[0]
    for i, k in enumerate(K):
        if st >= k[0]:
            if i + 1 < len(K) and st < K[i + 1][0]:
                w = sm((st - k[0]) / (K[i + 1][0] - k[0])); return tuple(k[j] * (1 - w) + K[i + 1][j] * w for j in range(1, 4))
            cur = k
    return cur[1:] if st >= K[-1][0] else K[0][1:]
def view(scene, to):
    if scene.startswith("P_"):
        z, cx, cy = kf(scene, o2s(to)); sc_ = W / DW * z * breath(to)
        hw, hh = W / 2 / sc_ / DW, PANEL_Y / 2 / sc_ / DH
        cx = min(max(cx, hw), 1 - hw); cy = min(max(cy, hh), 1 - hh)
        return dict(s=sc_, cx=cx, cy=cy, oy=PANEL_Y / 2), PANEL_Y
    if scene == "HOOK":
        v = dict(FULLV); v["s"] *= 1.0 + 0.06 * eo(to / 6.0, 2); return v, H
    if scene.startswith("FEET"):
        v = dict(FEETV); v["s"] *= breath(to); return v, H
    v = dict(CLOSEV); v["s"] *= breath(to)
    return v, H
TR = 0.40                                                  # layout transition length (s)
def view_at(to):
    sc = scene_at(to); v, py = view(sc, to)
    for s in segs[1:]:
        if abs(to - s["o"]) < TR / 2:
            i = segs.index(s); A = segs[i - 1]["scene"]; B = s["scene"]
            if A == B: break
            w = sm((to - s["o"] + TR / 2) / TR)
            va, pa = view(A, to); vb, pb = view(B, to)
            v = {k: va[k] * (1 - w) + vb[k] * w for k in va}; py = pa * (1 - w) + pb * w
            break
    return v, py
def warp(img, v):
    s = v["s"]; cx, cy = v["cx"] * DW, v["cy"] * DH
    M = np.float32([[s, 0, W / 2 - cx * s], [0, s, v["oy"] - cy * s]])
    fr = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    bl = cv2.GaussianBlur(fr, (0, 0), 1.0)
    return cv2.addWeighted(fr, 1.35, bl, -0.35, 0)

# ---------------- grade (warm, lively) ----------------
x = np.arange(256) / 255.0
base = 0.012 + x * 0.975 + 0.055 * np.sin(np.pi * x) * (x - 0.5) * 2
base = np.where(base > 0.88, 0.88 + (base - 0.88) * 0.8, base)
LUT = (np.stack([np.clip(base * 1.02 + 0.004, 0, 1), np.clip(base * 1.004, 0, 1), np.clip(base * 0.965, 0, 1)], 1) * 255).astype(np.uint8)
def grade(img):
    out = np.empty_like(img)
    for c in range(3): out[..., c] = LUT[img[..., c], c]
    hsv = cv2.cvtColor(out, cv2.COLOR_RGB2HSV).astype(np.float32)
    red = np.minimum(hsv[..., 0], 180 - hsv[..., 0])
    hsv[..., 1] *= 1.08 - 0.10 * np.clip(1 - red / 10, 0, 1)
    hsv[..., 1] = np.clip(hsv[..., 1], 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
yy, xx = np.mgrid[0:H, 0:W]
VIG = (1 - 0.30 * np.clip(((xx - W / 2) ** 2 / (W * 0.6) ** 2 + (yy - H / 2) ** 2 / (H * 0.58) ** 2) - 0.3, 0, 1) ** 1.2).astype(np.float32)[..., None]
VIGH = (1 - 0.55 * np.clip(((xx - W / 2) ** 2 / (W * 0.55) ** 2 + (yy - H * 0.45) ** 2 / (H * 0.5) ** 2) - 0.25, 0, 1) ** 1.1).astype(np.float32)[..., None]

# ---------------- matte (hook) ----------------
MK_M = None
def matte(src_t):
    global MK_M, MK_F0
    if MK_M is None:
        return None
        MK = np.load("cache/masks/raw_6.80.npz"); MK_F0 = int(MK["f0"]); MK_M = MK["m"]
    i = round(src_t * FPS) - MK_F0
    if i < 0 or i >= len(MK_M): return None
    return MK_M[i]

# ---------------- words / small captions ----------------
asr = json.load(open("cache/asr.json")); WORDS = []
for sg in asr:
    for a, b, w in sg["w"]:
        k = w.strip().strip(".,!?…").lower()
        if k: WORDS.append([a, b, k, False])
def kept(t):
    return any(s["a"] - 0.02 <= t <= s["b"] for s in segs)
CAPTXT = [(12.76, "у нас до того разбитые"), (15.06, "тротуарные дорожки"), (17.40, "что можно подвернуть ногу"),
 (21.04, "что на самом деле"), (22.48, "небезопасно"), (23.40, "у нас очень мало"), (24.98, "количества мест"),
 (27.92, "где можно гулять"), (29.38, "с комфортом"), (30.48, "и это"), (31.99, "буквально последнее время"), (34.60, "когда стали делать"),
 (35.62, "такие качественные"), (36.78, "прогулочные дороги"), (38.94, "такие как на Анхоре"), (40.18, "на Чиланзаре"), (41.52, "где Пионерская"),
 (43.24, "на Каракамыше"), (44.62, "есть тоже"), (45.26, "красивые дорожки"), (47.78, "я надеюсь"), (49.14, "что наши власти"), (52.44, "делают всё возможное"),
 (54.36, "чтобы сделать так"), (55.54, "чтобы было у нас"), (56.42, "комфортно"), (57.24, "качественно"), (59.08, "и мы получали"), (60.00, "большое удовольствие"),
 (61.10, "от вечерних"), (62.98, "дневных"), (63.66, "утренних"), (64.20, "пробежек"), (64.80, "прогулок")]
def src_end(t0):
    for s in segs:
        if s["a"] - 0.15 <= t0 < s["b"] + 0.01: 
            i = segs.index(s)
            while i + 1 < len(segs) and abs(segs[i + 1]["a"] - segs[i]["b"]) < 30 and segs[i + 1]["a"] > segs[i]["a"] and segs[i + 1]["o"] - (segs[i]["o"] + segs[i]["n"] / FPS) < 0.05 and segs[i + 1]["a"] - segs[i]["b"] < 8: i += 1
            return segs[i]["o"] + segs[i]["n"] / FPS
    return s2o(t0) + 1.5
CH = []
for i, (t0, txt) in enumerate(CAPTXT):
    ws = txt.split(); o0 = s2o(t0)
    on = s2o(CAPTXT[i + 1][0]) if i + 1 < len(CAPTXT) else CUT_END
    if not (o0 < on < o0 + 2.4): on = o0 + 1.6
    times = []; cand = [w for w in WORDS if t0 - 0.15 <= w[0] < t0 + 3]
    for k_, w in enumerate(ws):
        m = next((c for c in cand if c[2].replace("ё", "е")[:4] == w.lower().replace("ё", "е")[:4]), None)
        times.append(s2o(m[0]) if m else o0 + (on - o0) * k_ / len(ws))
        if m: cand = cand[cand.index(m) + 1:]
    times = [max(times[k_], times[k_ - 1]) if k_ else o0 for k_ in range(len(times))]
    CH.append([[times[k_], on if k_ == len(ws) - 1 else times[k_ + 1], w, False] for k_, w in enumerate(ws)])
if os.environ.get("CAPS"):
    for c in CH: print(round(c[0][0], 2), round(c[-1][1], 2), " ".join(x[2] for x in c))
    sys.exit()
CAPF = inter("Inter-SemiBold.otf", 46) if os.path.exists(INTER + "Inter-SemiBold.otf") else inter("InterDisplay-SemiBold.otf", 46)
def small_caption(img, to, y):
    for i, c in enumerate(CH):
        t0 = c[0][0] - 0.06; t1 = (CH[i + 1][0][0] - 0.06) if i + 1 < len(CH) else c[-1][1] + 0.4
        t1 = min(t1, c[-1][1] + 0.6)
        if t0 <= to < t1:
            txt = " ".join(x[2] for x in c); a = sm((to - t0) / 0.12) * (1 - sm((to - t1 + 0.1) / 0.1))
            d = ImageDraw.Draw(img); tw = d.textlength(txt, font=CAPF); x0 = (W - tw) / 2
            if y >= 1400:
                pl = Image.new("L", img.size, 0); ImageDraw.Draw(pl).rounded_rectangle([x0 - 26, y - 12, x0 + tw + 26, y + 64], 22, fill=int(150 * a))
                img.paste((12, 12, 14), (0, 0), pl)
            sh = Image.new("L", img.size, 0); ImageDraw.Draw(sh).text((x0, y + 3), txt, font=CAPF, fill=int(170 * a))
            img.paste((0, 0, 0), (0, 0), sh.filter(ImageFilter.GaussianBlur(5)))
            xx_ = x0
            for x in c:
                lit = to >= x[0] - 0.08
                col = (255, 255, 255) if lit else (200, 200, 200)
                d.text((xx_, y), x[2], font=CAPF, fill=col + (int(255 * a),) if img.mode == "RGBA" else col)
                xx_ += d.textlength(x[2] + " ", font=CAPF)
            return

# ---------------- big yellow words ----------------
BIGF = {}
def bigfont(s):
    if s not in BIGF: BIGF[s] = inter("InterDisplay-Black.otf", s)
    return BIGF[s]
BIGC = {}
def plate_sprite(lines, size, style):
    key = (tuple(lines), size, style)
    if key in BIGC: return BIGC[key]
    f = bigfont(size)
    while max(f.getlength(l) for l in lines) > 880 and size > 60: size -= 4; f = bigfont(size)
    lh = int(size * 1.02); px, py = 46, 34; wmax = int(max(f.getlength(l) for l in lines))
    bw, bh = wmax + 2 * px, lh * len(lines) + 2 * py - int(size * 0.12)
    pad = 40; im = Image.new("RGBA", (bw + 2 * pad, bh + 2 * pad), (0, 0, 0, 0))
    sh = Image.new("L", im.size, 0); ImageDraw.Draw(sh).rounded_rectangle([pad, pad + 14, pad + bw, pad + bh + 14], 30, fill=150)
    im.paste((0, 0, 0, 255), (0, 0), sh.filter(ImageFilter.GaussianBlur(16)))
    d = ImageDraw.Draw(im)
    fill, fg, rim = {"red": (RED, (255, 255, 255), (255, 255, 255)), "green": (GRN, (255, 255, 255), (255, 255, 255)), "warn": ((255, 197, 49), (24, 24, 24), (24, 24, 24))}[style]
    d.rounded_rectangle([pad, pad, pad + bw, pad + bh], 30, fill=fill + (255,))
    d.rounded_rectangle([pad + 10, pad + 10, pad + bw - 10, pad + bh - 10], 22, outline=rim + (255,), width=6)
    for n, l in enumerate(lines):
        d.text((pad + px + (wmax - f.getlength(l)) / 2, pad + py + n * lh - int(size * 0.2)), l, font=f, fill=fg + (255,))
    BIGC[key] = im; return im
HOOKC = {}
def hook_sprite(lines, size, hl):
    key = (tuple(lines), size, hl)
    if key in HOOKC: return HOOKC[key]
    f = bigfont(size); lh = int(size * 1.05); pad = 50
    wmax = int(max(f.getlength(l) for l in lines))
    im = Image.new("RGBA", (wmax + 2 * pad, lh * len(lines) + 2 * pad), (0, 0, 0, 0))
    m = Image.new("L", im.size, 0); dm = ImageDraw.Draw(m)
    for n, l in enumerate(lines): dm.text((pad + (wmax - f.getlength(l)) / 2, pad + n * lh - int(size * 0.2)), l, font=f, fill=255)
    im.paste((0, 0, 0, 255), (0, 6), m.filter(ImageFilter.GaussianBlur(10)).point(lambda v: int(v * 0.75)))
    d = ImageDraw.Draw(im)
    for n, l in enumerate(lines):
        x = pad + (wmax - f.getlength(l)) / 2; y = pad + n * lh - int(size * 0.2)
        for wd in l.split(" "):
            d.text((x, y), wd, font=f, fill=((255, 197, 49) if wd in hl else (255, 255, 255)) + (255,)); x += f.getlength(wd + " ")
    HOOKC[key] = im; return im
BIG = []
HOOKL = [(-1, ["ДАЖЕ КОГДА", "ТЫ ГУЛЯЕШЬ", "ПО ТРОТУАРУ…"])]
def big_layers(to):
    out = []
    if to < SCN["HOOK"][1]:
        lines = HOOKL[0][1]; t0 = 0
        for ts, ls in HOOKL:
            if ts < 0 or to >= s2o(ts): lines = ls; t0 = 0 if ts < 0 else s2o(ts)
        spr = hook_sprite(lines, 96, ("ТРОТУАРУ…",))
        q = SCN["HOOK"][1] - to; a_ = sm(q / 0.2)
        k = 1.0 + 0.015 * to
        w_, h_ = int(spr.size[0] * k), int(spr.size[1] * k); s2 = spr.resize((w_, h_), Image.BILINEAR)
        if a_ < 1: s2.putalpha(s2.getchannel("A").point(lambda v: int(v * a_)))
        out.append((s2, int(W / 2 - w_ / 2), int(395 - 50), False))
        return out
        # warning sign above
        sg = warn_sign(150); p = to; kk = 0.85 + 0.15 * spring(p / 0.7) if p > 0 else 1
        kk *= 1 + 0.04 * math.sin(to * 4)
        sz = int(sg.size[0] * kk); s3 = sg.resize((sz, sz), Image.BILINEAR)
        if a_ < 1: s3.putalpha(s3.getchannel("A").point(lambda v: int(v * a_)))
        out.append((s3, W // 2 - sz // 2, 250 - sz // 2 - 10, False))
        return out
    for a, b, lines, size, y, style in BIG:
        t0, t1 = s2o(a), s2o(b)
        if not (t0 <= to < t1): continue
        p = to - t0; q = t1 - to; spr = plate_sprite(lines, size, style)
        k = (0.7 + 0.3 * spring(p / 0.8)) * (1.0 + 0.012 * p)
        a_ = sm(p / 0.12) * sm(q / 0.12)
        w_, h_ = int(spr.size[0] * k), int(spr.size[1] * k); s2 = spr.resize((w_, h_), Image.BILINEAR)
        if a_ < 1: s2.putalpha(s2.getchannel("A").point(lambda v: int(v * a_)))
        out.append((s2, int(W / 2 - w_ / 2), int(y - h_ / 2), False))
    return out
WSC = {}
def warn_sign(sz):
    if sz in WSC: return WSC[sz]
    S2 = sz * 2; im = Image.new("RGBA", (S2, S2), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    tri = [(S2 / 2, S2 * 0.08), (S2 * 0.95, S2 * 0.9), (S2 * 0.05, S2 * 0.9)]
    d.polygon(tri, fill=(255, 255, 255, 255)); 
    inner = [(S2 / 2, S2 * 0.2), (S2 * 0.84, S2 * 0.83), (S2 * 0.16, S2 * 0.83)]
    d.polygon(inner, fill=RED + (255,))
    inner2 = [(S2 / 2, S2 * 0.31), (S2 * 0.75, S2 * 0.77), (S2 * 0.25, S2 * 0.77)]
    d.polygon(inner2, fill=(255, 255, 255, 255))
    # pedestrian pictogram
    c = (20, 20, 20, 255); cx = S2 / 2; u = S2 / 100
    d.ellipse([cx - 4 * u, 38 * u, cx + 4 * u, 46 * u], fill=c)
    d.line([(cx, 47 * u), (cx - 2 * u, 62 * u)], fill=c, width=int(5 * u))
    d.line([(cx - 2 * u, 62 * u), (cx - 9 * u, 73 * u)], fill=c, width=int(4.5 * u)); d.line([(cx - 2 * u, 62 * u), (cx + 6 * u, 73 * u)], fill=c, width=int(4.5 * u))
    d.line([(cx - 1 * u, 51 * u), (cx - 9 * u, 58 * u)], fill=c, width=int(4 * u)); d.line([(cx - 1 * u, 51 * u), (cx + 8 * u, 57 * u)], fill=c, width=int(4 * u))
    im = im.resize((sz, sz), Image.LANCZOS)
    sh = Image.new("RGBA", (sz, sz), (0, 0, 0, 0)); sh.paste((0, 0, 0, 140), (0, 6), im.getchannel("A").filter(ImageFilter.GaussianBlur(8)))
    WSC[sz] = Image.alpha_composite(sh, im); return WSC[sz]

# ---------------- paper drawings ----------------
SS = 2                                                      # supersample
PW, PH = W, H - PANEL_Y; CH_ = 860                         # content canvas height (before PSC scaling)
def jitter(pts, seed, amp=1.6):
    r = np.random.default_rng(seed); p = np.array(pts, float)
    return p + r.normal(0, amp, p.shape)
def polyline_partial(d, pts, frac, col, width):
    pts = np.array(pts, float); seg = np.linalg.norm(np.diff(pts, axis=0), axis=1); L = seg.sum()
    if L == 0 or frac <= 0: return None
    target = L * min(frac, 1); acc = 0; out = [tuple(pts[0] * SS)]
    for i, l in enumerate(seg):
        if acc + l >= target:
            q = pts[i] + (pts[i + 1] - pts[i]) * ((target - acc) / max(l, 1e-6)); out.append(tuple(q * SS)); break
        acc += l; out.append(tuple(pts[i + 1] * SS))
    d.line(out, fill=col, width=int(width * SS), joint="curve")
    r = width * SS / 2
    for p in (out[0], out[-1]): d.ellipse([p[0] - r, p[1] - r, p[0] + r, p[1] + r], fill=col)
    return np.array(out[-1]) / SS, (np.array(out[-1]) - np.array(out[-2])) / SS if len(out) > 1 else None
def curve(p0, p1, bend, n=40):
    p0, p1 = np.array(p0, float), np.array(p1, float); m = (p0 + p1) / 2; nrm = np.array([-(p1 - p0)[1], (p1 - p0)[0]]); nrm /= np.linalg.norm(nrm) + 1e-9
    c = m + nrm * bend; t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 2 * p0 + 2 * (1 - t) * t * c + t ** 2 * p1
def circle_pts(cx, cy, rx, ry, start=-100, sweep=350, n=60):
    a = np.radians(np.linspace(start, start + sweep, n)); return np.stack([cx + rx * np.cos(a), cy + ry * np.sin(a)], 1)
class E:  # drawing element
    def __init__(self, kind, t, **k): self.kind = kind; self.t = t; self.k = k
def T(t, x, y, txt, size=64, col=INK, anchor="mm", dur=None, w=7, out=None, bg=None): return E("text", t, x=x, y=y, txt=txt, size=size * 1.3, col=col, anchor=anchor, dur=dur or max(0.3, 0.03 * len(txt)), w=w, out=out, bg=bg)
def L(t, pts, col=INK, width=5, dur=0.45, arrow=False, seed=0): return E("line", t, pts=np.array(pts, float), col=col, width=width, dur=dur, arrow=arrow)
def C(t, cx, cy, rx, ry=None, col=RED, width=5, dur=0.45): return E("line", t, pts=circle_pts(cx, cy, rx, ry or rx), col=col, width=width, dur=dur, arrow=False)
def X(t, cx, cy, r=34, col=RED, width=7):
    return [L(t, [(cx - r, cy - r), (cx + r, cy + r)], col, width, 0.18, seed=int(cx)), L(t + 0.16, [(cx + r, cy - r), (cx - r, cy + r)], col, width, 0.18, seed=int(cy))]
def V(t, cx, cy, r=34, col=GRN, width=8):
    return [L(t, [(cx - r, cy), (cx - r * 0.3, cy + r * 0.7), (cx + r * 1.1, cy - r * 0.9)], col, width, 0.32, seed=int(cx + 3))]
def SHOE(t, x, y, s=1.0, col=INK, width=5, wide=True, dur=0.9):
    """side-profile sneaker; (x,y) = toe-bottom-left origin"""
    h = 1.0 if wide else 0.72
    P = [(0, 0), (300, 0), (306, -22), (302, -96), (288, -112), (258, -102), (228, -128), (204, -120), (160, -92),
         (110, -64), (60, -46), (24, -32), (4, -16), (0, 0)]
    P = [(px, py * h) for px, py in P]
    pts = [(x + px * s, y + py * s) for px, py in P]
    sole = [(x + 2 * s, y + 16 * s), (x + 304 * s, y + 16 * s)]
    lace = [L(t + dur * 0.7 + 0.05 * i, [(x + (120 + 28 * i) * s, y - (70 + 14 * i) * h * s), (x + (138 + 28 * i) * s, y - (52 + 14 * i) * h * s)], col, width * 0.7, 0.08, seed=i) for i in range(3)]
    return [L(t, pts, col, width, dur, seed=int(x)), L(t + dur * 0.8, sole, col, width, 0.3, seed=int(y)), *lace]

def CAR(t, x, y, col=BLUE, s=1.0, vx=0.0, tm=None, brake=False): return E("car", t, x=x, y=y, col=col, s=s, vx=vx, tm=tm, brake=brake, dur=0.25)
def PED(t, x, y, s=1.0, col=INK, vx=0.0, tm=None): return E("ped", t, x=x, y=y, col=col, s=s, vx=vx, tm=tm, dur=0.3)
def BIKE(t, x, y, s=1.0, col=GRN):
    r = 26 * s
    return [C(t, x - 34 * s, y, r, r, col, 4, 0.3), C(t + 0.1, x + 34 * s, y, r, r, col, 4, 0.3),
            L(t + 0.2, [(x - 34 * s, y), (x - 8 * s, y - 34 * s), (x + 22 * s, y - 34 * s), (x + 34 * s, y), (x, y), (x - 8 * s, y - 34 * s)], col, 4, 0.35, seed=int(x))]
def HEART(t, x, y, s=1.0, col=RED):
    a = np.linspace(0, 2 * np.pi, 80); hx = 16 * np.sin(a) ** 3; hy = -(13 * np.cos(a) - 5 * np.cos(2 * a) - 2 * np.cos(3 * a) - np.cos(4 * a))
    return [L(t, list(zip(x + hx * 5 * s, y + hy * 5 * s)), col, 7, 0.6, seed=int(x + y))]
def PIN(t, x, y, s=1.0, col=RED):
    return [C(t, x, y - 40 * s, 30 * s, 30 * s, col, 6, 0.35), L(t + 0.3, [(x - 28 * s, y - 30 * s), (x, y + 30 * s), (x + 28 * s, y - 30 * s)], col, 6, 0.3, seed=int(x)),
            C(t + 0.5, x, y - 40 * s, 9 * s, 9 * s, col, 5, 0.2)]
def RECT(t, x0, y0, x1, y1, col=INK, w=4, dur=0.5, seed=0): return L(t, [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)], col, w, dur, seed=seed)
def DASH(t, y, x0=40, x1=1040, col=INK, w=4, step=90, seed=0):
    return [L(t + 0.03 * i, [(x, y), (x + step * 0.55, y)], col, w, 0.08, seed=seed + i) for i, x in enumerate(np.arange(x0, x1, step))]
def PARK(t, cx, cy, r, seed=0, col=PARKC):
    rr = np.random.default_rng(seed); a = np.linspace(0, 2 * np.pi, 28, endpoint=False)
    rad = r * (1 + 0.16 * np.sin(3 * a + rr.random() * 6) + 0.08 * np.sin(5 * a + rr.random() * 6))
    return E("fill", t, pts=np.stack([cx + rad * np.cos(a) * 1.25, cy + rad * np.sin(a)], 1), c=(cx, cy), col=col, dur=0.5)
def BLOCK(t, x0, y0, x1, y1, col=(214, 208, 196)): return E("fill", t, pts=np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], float), c=((x0 + x1) / 2, (y0 + y1) / 2), col=col, dur=0.35)
def PINF(t, x, y, label, sub=None, s=1.0): return E("pin", t, x=x, y=y, s=s, dur=0.6, label=label, sub=sub)
def TREE(t, x, y, s=1.0): return [E("fill", t, pts=circle_pts(x, y - 34 * s, 26 * s, 26 * s, 0, 360, 24), c=(x, y - 34 * s), col=GRN, dur=0.4), L(t, [(x, y - 10 * s), (x, y + 14 * s)], (120, 84, 52), 7, 0.2)]
def SUN(t, x, y, r=42, col=YEL):
    out = [E("fill", t, pts=circle_pts(x, y, r * 0.62, r * 0.62, 0, 360, 30), c=(x, y), col=col, dur=0.4)]
    for k in range(8):
        a = k * np.pi / 4; out.append(L(t + 0.2 + 0.03 * k, [(x + r * 0.85 * np.cos(a), y + r * 0.85 * np.sin(a)), (x + r * 1.2 * np.cos(a), y + r * 1.2 * np.sin(a))], col, 6, 0.15))
    return out
def MOON(t, x, y, r=40, col=BLUE):
    a = np.radians(np.linspace(-120, 120, 30)); outer = np.stack([x + r * np.cos(a + np.pi), y + r * np.sin(a + np.pi)], 1)
    a2 = np.radians(np.linspace(120, -120, 30)); inner = np.stack([x + 14 + r * 0.78 * np.cos(a2 + np.pi), y + r * 0.78 * np.sin(a2 + np.pi)], 1)
    return [E("fill", t, pts=np.concatenate([outer, inner]), c=(x, y), col=col, dur=0.4)]
def SUNRISE(t, x, y, r=42, col=(240, 120, 40)):
    a = np.radians(np.linspace(180, 360, 24)); half = np.stack([x + r * 0.7 * np.cos(a), y + 10 + r * 0.7 * np.sin(a)], 1)
    out = [E("fill", t, pts=half, c=(x, y), col=col, dur=0.4), L(t + 0.2, [(x - r * 1.3, y + 12), (x + r * 1.3, y + 12)], INK, 5, 0.25)]
    for k in range(5):
        aa = np.pi + (k + 1) * np.pi / 6; out.append(L(t + 0.3 + 0.03 * k, [(x + r * 0.95 * np.cos(aa), y + 10 + r * 0.95 * np.sin(aa)), (x + r * 1.25 * np.cos(aa), y + 10 + r * 1.25 * np.sin(aa))], col, 5, 0.12))
    return out
def CHECKROW(t, x, y, txt, size=58):
    return [E("fill", t, pts=np.array([(x - 30, y - 30), (x + 30, y - 30), (x + 30, y + 30), (x - 30, y + 30)], float), c=(x, y), col=GRN, dur=0.3),
            L(t + 0.2, [(x - 16, y), (x - 4, y + 13), (x + 18, y - 14)], (255, 255, 255), 7, 0.25), T(t + 0.15, x + 56, y, txt, size, INK, "lm")]
def DOTS(t, pts, col=GRN, w=8, dur=0.8, step=26):
    P = np.array(pts, float); seg = np.linalg.norm(np.diff(P, axis=0), axis=1); cum = np.concatenate([[0], np.cumsum(seg)]); out = []
    n = int(cum[-1] // step)
    for i in range(n):
        d0 = i * step; d1 = d0 + step * 0.55
        q0 = np.array([np.interp(d0, cum, P[:, 0]), np.interp(d0, cum, P[:, 1])]); q1 = np.array([np.interp(d1, cum, P[:, 0]), np.interp(d1, cum, P[:, 1])])
        out.append(L(t + dur * i / max(n, 1), [tuple(q0), tuple(q1)], col, w, 0.05))
    return out
def scene_items(scene):
    o = s2o
    if scene == "P_FEW":
        it = [T(o(19.0), 540, 52, "тротуар", 60, INK)]
        for k in range(7):
            x0 = 40 + 145 * k; it.append(BLOCK(o(19.0) + 0.05 * k, x0, 110, x0 + 135, 230, (222, 216, 204)))
        for k, (x, y) in enumerate([(150, 120), (420, 160), (700, 125), (930, 170)]):
            it.append(L(o(19.6) + 0.12 * k, [(x, y), (x + 18, y + 30), (x + 6, y + 58), (x + 30, y + 95)], RED, 5, 0.25))
        it += [PED(o(19.4), 200, 218, 1.7, INK, 70, o(19.4)),
               T(o(22.4), 540, 300, "небезопасно", 84, RED)]
        for k, (x0, y0) in enumerate([(60, 390), (330, 390), (600, 390), (860, 390), (60, 560), (330, 560), (600, 560), (860, 560)]):
            it.append(BLOCK(o(23.5) + 0.05 * k, x0, y0, x0 + 220, y0 + 140))
        it += [PARK(o(26.0), 438, 630, 34, 3), PARK(o(26.3), 968, 460, 30, 5),
               T(o(24.6), 540, 755, "очень мало мест,", 58, INK), T(o(27.9), 540, 830, "где гулять с комфортом", 48, GRN)]
        return it
    if scene == "P_MAP":
        it = [T(o(31.7), 540, 52, "в последнее время", 58, INK, out=o(35.55)), T(o(35.6), 540, 52, "качественные прогулочные дороги", 40, INK),
              L(o(30.6), curve((40, 150), (1040, 330), -90), WATER, 34, 0.9)]
        for k, (x0, y0, x1, y1) in enumerate([(80, 260, 260, 380), (600, 470, 780, 600), (850, 130, 1030, 230), (120, 650, 300, 760), (820, 650, 1000, 760)]):
            it.append(BLOCK(o(30.8) + 0.06 * k, x0, y0, x1, y1))
        it += [PARK(o(39.4), 360, 300, 70, 1), *DOTS(o(39.8), curve((240, 330), (500, 250), 40)), PINF(o(39.5), 360, 270, "Анхор"),
               PARK(o(40.6), 800, 380, 80, 2), *DOTS(o(41.0), curve((690, 410), (920, 340), -40)), PINF(o(40.7), 800, 350, "Чиланзар", "Пионерская" if True else None),
               PARK(o(43.9), 470, 600, 80, 4), *DOTS(o(44.3), curve((350, 630), (600, 560), 50)), PINF(o(44.1), 470, 570, "Каракамыш"),
               T(o(45.3), 540, 820, "красивые дорожки", 60, GRN)]
        return it
    if scene == "P_HOPE":
        it = [T(o(47.9), 540, 52, "я надеюсь", 64, INK), *DOTS(o(52.6), curve((60, 160), (1020, 160), 30), GRN, 8, 1.2)]
        for k in range(5): it += TREE(o(53.4) + 0.15 * k, 130 + 200 * k, 130, 0.9)
        it += [PED(o(55.4), 120, 200, 0.9, INK, 120, o(55.4)), PED(o(55.6), 700, 200, 0.9, RED, 90, o(55.6)),
               *CHECKROW(o(56.4), 330, 290, "комфортно"), *CHECKROW(o(57.25), 330, 380, "качественно"),
               T(o(60.0), 540, 480, "большое удовольствие", 60, RED),
               *MOON(o(61.4), 240, 610), T(o(61.6), 240, 700, "вечерних", 46, INK),
               *SUN(o(62.9), 540, 610), T(o(63.0), 540, 700, "дневных", 46, INK),
               *SUNRISE(o(63.6), 840, 610), T(o(63.7), 840, 700, "утренних", 46, INK)]
        return it
    return []
def box(t, x, y, tc):
    r = 30
    return [L(t, [(x - r, y - r), (x + r, y - r), (x + r, y + r), (x - r, y + r), (x - r, y - r)], INK, 4, 0.35, seed=int(y)), *V(tc, x + 6, y - 4, 30)]
ITEMS = {sc: [e for it in scene_items(sc) for e in (it if isinstance(it, list) else [it])] for sc in SPLITV}

TXTC = {}
TXF = {}
def txfont(sz):
    if sz not in TXF: TXF[sz] = inter("Inter-ExtraBold.otf", sz) if os.path.exists(INTER + "Inter-ExtraBold.otf") else inter("InterDisplay-ExtraBold.otf", sz)
    return TXF[sz]
def text_sprite(txt, size, col, w, bg=None):
    key = (txt, size, col, w, bg)
    if key not in TXTC:
        f = txfont(int(size * SS)); bb = f.getbbox(txt)
        im = Image.new("RGBA", (bb[2] - bb[0] + 20, bb[3] - bb[1] + 20 + int(size * 0.3 * SS)), (0, 0, 0, 0))
        ImageDraw.Draw(im).text((10 - bb[0], 10 - bb[1]), txt, font=f, fill=col + (255,))
        TXTC[key] = im
    return TXTC[key]
PAPER_TEX = None
def paper_base():
    global PAPER_TEX
    if PAPER_TEX is None:
        r = np.random.default_rng(3)
        im = Image.new("RGB", (PW * SS, CH_ * SS), PAPER); d = ImageDraw.Draw(im)
        for x in range(-200, PW * SS + 400, 340): d.line([(x, 0), (x - 120, CH_ * SS)], fill=(250, 248, 242), width=26)
        for y in range(60, CH_ * SS, 300): d.line([(0, y), (PW * SS, y + 70)], fill=(250, 248, 242), width=22)
        arr = np.array(im, np.float32) + r.normal(0, 2.2, (CH_ * SS, PW * SS, 1)).astype(np.float32)
        PAPER_TEX = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")
    return PAPER_TEX.copy()
def chalk_mask(): return 1.0
PINC = {}
def pin_sprite(label, sub):
    key = (label, sub)
    if key in PINC: return PINC[key]
    f = txfont(58 * SS); f2 = txfont(40 * SS); tw = f.getlength(label); tw2 = f2.getlength(sub) if sub else 0
    bw = int(max(tw, tw2) + 56 * SS); bh = int((100 if sub else 80) * SS); pr = 30 * SS
    Wd = max(bw, int(pr * 2.4)); Ht = bh + int(pr * 3.4) + 20 * SS
    im = Image.new("RGBA", (Wd + 40, Ht + 40), (0, 0, 0, 0)); d = ImageDraw.Draw(im); cx = (Wd + 40) / 2
    sh = Image.new("L", im.size, 0); ds = ImageDraw.Draw(sh); ds.rounded_rectangle([cx - bw / 2, 20 + 8, cx + bw / 2, 20 + bh + 8], 18 * SS, fill=110)
    im.paste((0, 0, 0, 255), (0, 0), sh.filter(ImageFilter.GaussianBlur(10)))
    d.rounded_rectangle([cx - bw / 2, 20, cx + bw / 2, 20 + bh], 18 * SS, fill=(255, 255, 255, 255))
    d.text((cx - tw / 2, 20 + 6 * SS), label, font=f, fill=INK + (255,))
    if sub: d.text((cx - tw2 / 2, 20 + 64 * SS), sub, font=f2, fill=(110, 116, 126, 255))
    py = 20 + bh + 14 * SS
    d.ellipse([cx - pr, py, cx + pr, py + 2 * pr], fill=RED + (255,)); d.polygon([(cx - pr * 0.86, py + pr * 1.5), (cx + pr * 0.86, py + pr * 1.5), (cx, py + pr * 3.2)], fill=RED + (255,))
    d.ellipse([cx - pr * 0.38, py + pr * 0.62, cx + pr * 0.38, py + pr * 1.38], fill=(255, 255, 255, 255))
    PINC[key] = (im, cx, py + pr * 3.2); return PINC[key]
def car_draw(d, x, y, s, col, brake):
    w, h = 118 * s * SS, 56 * s * SS; X0, Y0 = x * SS - w / 2, y * SS - h / 2
    d.rounded_rectangle([X0, Y0, X0 + w, Y0 + h], int(16 * s * SS), fill=col + (255,), outline=INK + (255,), width=int(3 * SS))
    d.rounded_rectangle([X0 + w * 0.58, Y0 + h * 0.16, X0 + w * 0.78, Y0 + h * 0.84], int(6 * s * SS), fill=(30, 34, 40, 255))
    d.rounded_rectangle([X0 + w * 0.14, Y0 + h * 0.2, X0 + w * 0.3, Y0 + h * 0.8], int(5 * s * SS), fill=(30, 34, 40, 255))
    if brake:
        for yy in (Y0 + h * 0.18, Y0 + h * 0.82):
            rr = 6 * s * SS; d.ellipse([X0 - rr * 0.3, yy - rr, X0 + rr * 1.7, yy + rr], fill=(255, 40, 30, 255))
def ped_draw(d, x, y, s, col, ph):
    u = s * SS; X, Y = x * SS, y * SS; c = col + (255,); w = int(5 * u)
    sw = 10 * math.sin(ph) * u
    d.ellipse([X - 9 * u, Y - 62 * u, X + 9 * u, Y - 44 * u], fill=c)
    d.line([(X, Y - 42 * u), (X, Y - 14 * u)], fill=c, width=w)
    d.line([(X, Y - 14 * u), (X - 4 * u + sw, Y + 14 * u)], fill=c, width=w); d.line([(X, Y - 14 * u), (X + 4 * u - sw, Y + 14 * u)], fill=c, width=w)
    d.line([(X, Y - 36 * u), (X - 12 * u - sw * 0.6, Y - 16 * u)], fill=c, width=int(4 * u)); d.line([(X, Y - 36 * u), (X + 12 * u + sw * 0.6, Y - 16 * u)], fill=c, width=int(4 * u))
def wrapx(x): return (x + 160) % 1400 - 160
def draw_paper(scene, to, wipe=1.0):
    lay = Image.new("RGBA", (PW * SS, CH_ * SS), (0, 0, 0, 0)); d = ImageDraw.Draw(lay)
    for e in ITEMS.get(scene, []):
        p = (to - e.t) / e.k["dur"]
        if p <= 0: continue
        if e.k.get("out") is not None and to >= e.k["out"]: continue
        if e.kind == "fill":
            k_ = 0.2 + 0.8 * spring(min(p, 1.5) / 1.0 if p < 1.5 else 1.0) if p < 1.5 else 1.0
            c = np.array(e.k["c"]); P = (c + (e.k["pts"] - c) * k_) * SS
            d.polygon([tuple(q) for q in P], fill=e.k["col"] + (255,)); continue
        if e.kind == "pin":
            im, ax, ay = pin_sprite(e.k["label"], e.k["sub"]); k_ = min(1.0, 0.3 + 0.7 * spring(min(p, 1.5)))
            yy = e.k["y"] * SS - (1 - eo(min(p, 1))) * 60 * SS
            sw, sh_ = int(im.size[0] * k_), int(im.size[1] * k_); im2 = im.resize((max(sw, 1), max(sh_, 1)), Image.BILINEAR)
            lay.alpha_composite(im2, (int(e.k["x"] * SS - ax * k_), int(yy - ay * k_))); continue
        if e.kind in ("car", "ped"):
            k = e.k; x = k["x"] + (k["vx"] * max(0, to - k["tm"]) if k["tm"] is not None else 0)
            if k["vx"]: x = wrapx(x)
            sc = k["s"] * (0.6 + 0.4 * eo(min(p, 1)))
            if e.kind == "car": car_draw(d, x, k["y"], sc, k["col"], k["brake"] and not (k["tm"] is not None and to > k["tm"] + 0.3))
            else: ped_draw(d, x, k["y"], sc, k["col"], (to * 9 if k["vx"] else 0.0))
        elif e.kind == "line":
            r = polyline_partial(d, e.k["pts"], eo(p, 2), e.k["col"] + (255,), e.k["width"])
            if e.k["arrow"] and p >= 1 and r is not None:
                pts = np.array(e.k["pts"]); tip = pts[-1]; dv = pts[-1] - pts[-4]; dv /= np.linalg.norm(dv) + 1e-9; nv = np.array([-dv[1], dv[0]])
                for sgn in (1, -1):
                    q = tip - dv * 26 + nv * 16 * sgn
                    d.line([tuple(tip * SS), tuple(q * SS)], fill=e.k["col"] + (255,), width=int(e.k["width"] * SS))
        else:
            spr = text_sprite(e.k["txt"], e.k["size"], e.k["col"], e.k["w"])
            reveal = eo(p, 1.6); cw = int(spr.size[0] * min(1, reveal))
            if cw <= 0: continue
            part = spr.crop((0, 0, cw, spr.size[1]))
            x, y = e.k["x"] * SS, e.k["y"] * SS; sw, sh = spr.size
            x0 = x - sw / 2 if e.k["anchor"] == "mm" else x
            lay.alpha_composite(part, (int(x0), int(y - sh / 2 + e.k["size"] * 0.12 * SS)))
    canvas = lay.resize((PW, CH_), Image.LANCZOS)
    content = canvas.resize((int(PW * PSC), int(CH_ * PSC)), Image.LANCZOS)
    base = paper_base().resize((PW, PH), Image.LANCZOS).convert("RGBA")
    base.alpha_composite(content, (int(PW * (1 - PSC) / 2), 14))
    return np.array(base.convert("RGB"))

# ---------------- realistic b-roll panel ----------------
BR = [  # (src start, file, chip, style, pin)
    (12.76, "b01", "разбитые тротуарные дорожки", "warn", False),
    (15.06, "b02", None, None, False),
    (17.40, "b03", "можно подвернуть ногу", "red", False),
    (21.04, "b04", "небезопасно", "red", False),
    (23.40, "b05", "очень мало мест", "warn", False),
    (27.92, "b06", "где гулять с комфортом", "white", False),
    (30.42, "b07", "в последнее время", "white", False),
    (35.62, "b08", "качественные прогулочные дороги", "green", False),
    (39.40, "b09", "Анхор", "pin", True),
    (40.50, "b10", "Чиланзар · Пионерская", "pin", True),
    (43.60, "b11", "Каракамыш", "pin", True),
    (47.30, "b12", None, None, False),
    (58.90, "b13", None, None, False),
    (62.90, "b14", None, None, False),
]
CHIPS = [(56.42, 58.90, "комфортно · качественно", "green"), (61.40, 62.90, "вечерних", "white"), (62.90, 64.20, "дневных · утренних", "white"), (64.20, 99, "пробежек, прогулок", "green")]
BRIMG = {}
def brimg(n):
    if n not in BRIMG:
        a = cv2.cvtColor(cv2.imread(f"broll/{n}.jpg"), cv2.COLOR_BGR2RGB).astype(np.float32)
        a = a * np.array([1.03, 1.0, 0.95]) ; a = (a - 128) * 1.04 + 128
        BRIMG[n] = np.clip(a, 0, 255).astype(np.uint8)
    return BRIMG[n]
BRO = [(s2o(t), n, c, st, pn) for t, n, c, st, pn in BR]
def br_frame(i, to):
    t0 = BRO[i][0]; t1 = BRO[i + 1][0] if i + 1 < len(BRO) else CUT_END + 1
    p = min(max((to - t0) / max(t1 - t0 + 0.6, 1), 0), 1.2)
    img = brimg(BRO[i][1]); k = 1080 / 1400 * 1.06
    zt = 1.0 + 0.05 * p; zb = 1.0 + 0.13 * p                # dolly forward: ground comes closer faster
    sgn = 1 if i % 2 == 0 else -1; cx = 700 + sgn * (-25 + 50 * p); cy = 700 - 20 * p
    hwt, hwb = 540 / (k * zt), 540 / (k * zb); hh = PH / 2 / (k * (zt + zb) / 2)
    src = np.float32([[cx - hwt, cy - hh], [cx + hwt, cy - hh], [cx + hwb, cy + hh], [cx - hwb, cy + hh]])
    dst = np.float32([[0, 0], [W, 0], [W, PH], [0, PH]])
    return cv2.warpPerspective(img, cv2.getPerspectiveTransform(src, dst), (W, PH), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
CHIPC = {}
def chip_sprite(txt, style):
    key = (txt, style)
    if key in CHIPC: return CHIPC[key]
    f = txfont(54 * SS); tw = f.getlength(txt); pin = style == "pin"
    px, h = 34 * SS, 92 * SS; iw = 56 * SS if pin else 0
    bw = int(tw + 2 * px + iw); pad = 30 * SS
    im = Image.new("RGBA", (bw + 2 * pad, h + 2 * pad), (0, 0, 0, 0))
    sh = Image.new("L", im.size, 0); ImageDraw.Draw(sh).rounded_rectangle([pad, pad + 10 * SS, pad + bw, pad + h + 10 * SS], h // 2, fill=150)
    im.paste((0, 0, 0, 255), (0, 0), sh.filter(ImageFilter.GaussianBlur(12 * SS)))
    fill, fg = {"warn": ((255, 197, 49), (24, 24, 24)), "red": (RED, (255, 255, 255)), "green": (GRN, (255, 255, 255)),
                "white": ((255, 255, 255), INK), "pin": ((255, 255, 255), INK)}[style]
    d = ImageDraw.Draw(im); d.rounded_rectangle([pad, pad, pad + bw, pad + h], h // 2, fill=fill + (255,))
    if pin:
        cx, cy, r = pad + px + 20 * SS, pad + h * 0.42, 17 * SS
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=RED + (255,)); d.polygon([(cx - r * 0.85, cy + r * 0.5), (cx + r * 0.85, cy + r * 0.5), (cx, cy + r * 2.3)], fill=RED + (255,))
        d.ellipse([cx - r * 0.4, cy - r * 0.4, cx + r * 0.4, cy + r * 0.4], fill=(255, 255, 255, 255))
    d.text((pad + px + iw, pad + h / 2), txt, font=f, fill=fg + (255,), anchor="lm")
    im = im.resize((im.size[0] // SS, im.size[1] // SS), Image.LANCZOS); CHIPC[key] = im; return im
def draw_broll(to):
    i = 0
    for j, b in enumerate(BRO):
        if to >= b[0] - 1e-6: i = j
    fr = br_frame(i, to)
    if i > 0 and to - BRO[i][0] < 0.35:                    # crossfade from previous shot
        w = sm((to - BRO[i][0]) / 0.35); fr = (br_frame(i - 1, to).astype(np.float32) * (1 - w) + fr.astype(np.float32) * w).astype(np.uint8)
    g = np.linspace(0, 1, PH)[:, None, None]; fr = (fr.astype(np.float32) * (1 - 0.35 * np.clip((g - 0.55) / 0.45, 0, 1) ** 1.5)).astype(np.uint8)
    pil = Image.fromarray(fr).convert("RGBA")
    chips = []
    for t0, n, c, st, pn in BRO:
        if c: chips.append((t0 + 0.15, (BRO[BRO.index((t0, n, c, st, pn)) + 1][0] if BRO.index((t0, n, c, st, pn)) + 1 < len(BRO) else 999), c, st))
    for a, b, c, st in CHIPS: chips.append((s2o(a), s2o(b) if b < 90 else 999, c, st))
    for t0, t1, c, st in chips:
        if t0 <= to < t1:
            spr = chip_sprite(c, st); p = to - t0; q = t1 - to
            a_ = sm(p / 0.25) * sm(q / 0.2); k_ = 0.85 + 0.15 * spring(min(p / 0.6, 1.5))
            s2 = spr.resize((int(spr.size[0] * k_), int(spr.size[1] * k_)), Image.BILINEAR)
            if a_ < 1: s2.putalpha(s2.getchannel("A").point(lambda v: int(v * a_)))
            y = int(560 - s2.size[1] / 2 + 30 * (1 - eo(min(p / 0.4, 1))))
            pil.alpha_composite(s2, (W // 2 - s2.size[0] // 2, y))
    return np.array(pil.convert("RGB"))

# ---------------- end card ----------------
LOGO = Image.open("/home/user/rieker-montaj/projects/gm/assets/rieker_circle.png").convert("RGBA")
def end_card(te):
    pb = paper_base().resize((W, CH_), Image.LANCZOS)
    full = Image.new("RGB", (W, H), PAPER)
    for k in range(3): full.paste(pb, (0, k * CH_))
    full = full.convert("RGBA"); d = ImageDraw.Draw(full)
    P = curve((-40, 1500), (1120, 1380), 120, 80); seg = np.linalg.norm(np.diff(P, axis=0), axis=1); cum = np.concatenate([[0], np.cumsum(seg)])
    off = (te * 160) % 46
    for d0 in np.arange(-46 + off, cum[-1], 46):
        q0 = [np.interp(d0, cum, P[:, j]) for j in (0, 1)]; q1 = [np.interp(d0 + 24, cum, P[:, j]) for j in (0, 1)]
        d.line([tuple(q0), tuple(q1)], fill=GRN + (255,), width=12)
    k = spring(te / 0.8); ls = int(340 * (0.7 + 0.3 * k)); lg = LOGO.resize((ls, ls), Image.LANCZOS)
    if te < 0.3: lg.putalpha(lg.getchannel("A").point(lambda v: int(v * te / 0.3)))
    full.alpha_composite(lg, (W // 2 - ls // 2, 560 - ls // 2))
    for t0, y, txt, size, col in [(0.35, 880, "гулять", 96, INK), (0.7, 1000, "с комфортом", 108, GRN), (1.1, 1150, "Rieker", 110, RED)]:
        p = (te - t0) / 0.45
        if p > 0:
            spr = text_sprite(txt, size, col, 7); spr = spr.resize((spr.size[0] // SS, spr.size[1] // SS), Image.LANCZOS)
            k2 = 0.85 + 0.15 * spring(min(p, 1.5)); a2 = sm(p)
            s2 = spr.resize((int(spr.size[0] * k2), int(spr.size[1] * k2)), Image.BILINEAR)
            if a2 < 1: s2.putalpha(s2.getchannel("A").point(lambda v: int(v * a2)))
            full.alpha_composite(s2, (W // 2 - s2.size[0] // 2, y - s2.size[1] // 2))
    return np.array(full.convert("RGB"))

# ---------------- source decode ----------------
def decoder(a):
    "full-res rotate"
    f0 = round(a * FPS)
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-ss", f"{f0 / FPS:.3f}", "-i", "src/raw.mp4", "-vf", "transpose=1",
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE, bufsize=DW * DH * 3)
    return p
GRAIN = np.random.default_rng(7).normal(0, 1, (8, H // 2, W // 2)).astype(np.float32)

# ---------------- main ----------------
k0, k1 = (round(RANGE[0] * FPS), round(RANGE[1] * FPS)) if RANGE else (0, NF)
enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                        "-c:v", "libx264", "-preset", "medium", "-crf", "14", "-pix_fmt", "yuv420p", OUT], stdin=subprocess.PIPE)
prev_last = None; XF = 3
for si, s in enumerate(segs):
    so, sn = round(s["o"] * FPS), s["n"]
    if so + sn <= k0 or so >= k1: continue
    j0 = max(0, k0 - so); p = decoder(s["a"] + j0 / FPS)
    for j in range(j0, sn):
        k = so + j
        if k >= k1: break
        b = p.stdout.read(DW * DH * 3)
        if len(b) < DW * DH * 3: b = last_b
        last_b = b
        src = np.frombuffer(b, np.uint8).reshape(DH, DW, 3)
        to = k / FPS; st = s["a"] + j / FPS
        v, py = view_at(to)
        fr = grade(warp(src, v))
        if j < XF and prev_last is not None:
            w = (j + 1) / (XF + 1); fr = (prev_last * (1 - w) + fr * w).astype(np.uint8)
        if j == sn - 1: prev_last = fr.copy()
        sc = s["scene"]; full = not sc.startswith("P_")
        f32 = fr.astype(np.float32) * (VIG)
        img = Image.fromarray(np.clip(f32, 0, 255).astype(np.uint8))
        # big words
        layers = big_layers(to)
        if layers:
            mt = matte(st) if sc == "HOOK" else None
            for spr, x0, y0, behind in layers:
                lay = Image.new("RGBA", (W, H), (0, 0, 0, 0)); lay.paste(spr, (x0, y0), spr)
                if behind and mt is not None:
                    m = cv2.resize(mt, (DW, DH)); m = cv2.warpAffine(m, np.float32([[v["s"], 0, W / 2 - v["cx"] * DW * v["s"]], [0, v["s"], v["oy"] - v["cy"] * DH * v["s"]]]), (W, H))
                    a = np.array(lay.getchannel("A"), np.float32) * (1 - np.clip((m.astype(np.float32) - 40) / 150, 0, 1))
                    lay.putalpha(Image.fromarray(a.astype(np.uint8)))
                img = Image.alpha_composite(img.convert("RGBA"), lay).convert("RGB")
        # paper panel
        if py < H - 1:
            pa_ = draw_broll(to)
            pap = Image.fromarray(pa_); y0 = int(round(py))
            sh = Image.new("L", (W, 40), 0); ImageDraw.Draw(sh).rectangle([0, 20, W, 40], fill=90)
            img.paste((0, 0, 0), (0, y0 - 30), sh.filter(ImageFilter.GaussianBlur(10)))
            img.paste(pap.crop((0, 0, W, min(PH, H - y0))), (0, y0))
            ImageDraw.Draw(img).rectangle([0, y0, W, y0 + 7], fill=RED)
        # small captions
        cy_ = int(py) - 110 if py < H - 1 else 1500
        small_caption(img, to, cy_)
        arr = np.array(img).astype(np.float32)
        g = cv2.resize(GRAIN[k % 8], (W, H)); arr += g[..., None] * 1.0
        enc.stdin.write(np.clip(arr, 0, 255).astype(np.uint8).tobytes())
        if k % 50 == 0: print("frame", k, "/", NF, flush=True)
    p.kill()
# end card
for k in range(max(k0, round(CUT_END * FPS)), min(k1, NF)):
    te = k / FPS - CUT_END
    fr = end_card(te)
    if te < 0.4 and prev_last is not None:   # paper rises over last frame
        y = int(H * (1 - eo(te / 0.4)))
        base = prev_last.copy(); base[y:] = fr[:H - y] if y < H else base[y:]
        fr = base
    enc.stdin.write(fr.tobytes())
enc.stdin.close(); enc.wait(); print("done", OUT, TOTAL)
