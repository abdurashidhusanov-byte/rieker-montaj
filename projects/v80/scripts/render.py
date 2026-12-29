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
INK = (242, 242, 236); RED = (255, 92, 76); GRN = (88, 214, 132); PAPER = (40, 42, 46)
YEL = (255, 197, 49); BLUE = (47, 123, 239); YEL2 = (214, 160, 0)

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
SPLITV = {k: 1 for k in ("P_GOOD", "P_SIDE", "P_CARS", "P_EURO", "P_TRAFFIC", "P_CARE")}
VK = {
    "P_GOOD": [(30.0, 1.60, 0.30, 0.47), (62.0, 1.76, 0.30, 0.465)],
    "P_SIDE": [(66.0, 1.78, 0.30, 0.465), (84.0, 1.66, 0.30, 0.47)],
    "P_CARS": [(90.0, 1.62, 0.30, 0.47), (97.0, 1.72, 0.30, 0.465)],
    "P_EURO": [(96.0, 1.72, 0.30, 0.465), (106.0, 1.60, 0.30, 0.47)],
    "P_TRAFFIC": [(132.0, 1.64, 0.30, 0.47), (147.0, 1.76, 0.30, 0.465)],
    "P_CARE": [(106.0, 1.76, 0.30, 0.465), (124.0, 1.64, 0.30, 0.47)],
}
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
CAPTXT = [(32.55, "хороший вопрос"), (33.51, "я хотел сказать"), (36.47, "что за это время"), (38.17, "произошли"), (38.87, "хорошие преобразования"), (41.07, "я живу"), (42.65, "будем так говорить"), (44.83, "на Чиланзаре"),
 (52.99, "нам дом покрасили"), (54.23, "сделали беседки"), (55.83, "благоустроили"), (56.63, "придомовую территорию"), (59.61, "садик сделали для детей"),
 (67.07, "но в то же время"), (68.85, "я вижу что в городе"), (71.17, "нет абсолютно тротуаров"), (72.89, "вот это такая печаль"),
 (74.31, "большая на самом деле"), (75.49, "что практически человек"), (78.09, "без машины"), (79.27, "себя чувствует"), (81.37, "небезопасно в городе"),
 (84.00, "могут сбить"), (85.41, "могут покалечить"), (87.47, "проезжающая машина"),
 (90.21, "то есть наш город"), (92.05, "фактически сделан"), (93.51, "для автомобилистов"), (94.23, "а не для пешеходов"),
 (96.75, "мы же видим"), (98.35, "как в европейских странах"), (99.99, "сделано"), (100.53, "очень много тротуаров"), (101.91, "много для велодорожек"), (103.97, "сделано и так далее"),
 (132.69, "второй момент"), (133.73, "конечно пробки"), (135.63, "это такая тоже"), (136.77, "головная боль"), (138.95, "хотелось бы чтобы"),
 (141.09, "наш город был без пробок"), (144.33, "был хороший"), (145.71, "грамотный трафик"),
 (106.83, "всё-таки я надеюсь"), (108.33, "что в проекте у нас"), (110.31, "будут преобразования"), (113.03, "и позаботятся"), (115.41, "о наших жителях"),
 (116.61, "скажем так"), (118.29, "как мы со своей стороны"), (119.87, "заботимся по обуви"),
 (123.51, "и привозим"), (124.25, "комфортную обувь"), (125.33, "чтобы человек"), (126.53, "много ходил"), (128.13, "и не получал"), (129.99, "дискомфорта")]
ENDS = {30.75, 61.95, 83.02, 90.26, 96.5, 105.56, 146.9, 123.44, 130.84}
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
    fill, fg, rim = {"blue": (BLUE, (255, 255, 255), (255, 255, 255)), "warn": (YEL, (24, 24, 24), (24, 24, 24))}[style]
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
            d.text((x, y), wd, font=f, fill=(YEL if wd.strip("?") in hl else (255, 255, 255)) + (255,)); x += f.getlength(wd + " ")
    HOOKC[key] = im; return im
BIG = [  # (src in, src out, lines, size, y, style)
    (84.80, 86.20, ["МОГУТ СБИТЬ"], 112, 1230, "warn"),
    (86.20, 90.30, ["МОГУТ", "ПОКАЛЕЧИТЬ"], 112, 1230, "warn"),
    (124.20, 126.45, ["КОМФОРТНАЯ", "ОБУВЬ"], 108, 1230, "blue"),
    (126.45, 128.60, ["ЧТОБЫ МНОГО", "ХОДИТЬ"], 104, 1230, "blue"),
    (128.60, 131.40, ["БЕЗ", "ДИСКОМФОРТА"], 108, 1230, "blue"),
]
HOOKL = [(-1, ["КАКИЕ ПРОБЛЕМЫ"]), (29.25, ["КАКИЕ ПРОБЛЕМЫ", "ВАС БЕСПОКОЯТ"]), (29.95, ["КАКИЕ ПРОБЛЕМЫ", "ВАС БЕСПОКОЯТ", "БОЛЬШЕ ВСЕГО?"])]
def big_layers(to):
    out = []
    if to < SCN["HOOK"][1]:
        lines = HOOKL[0][1]; t0 = 0
        for ts, ls in HOOKL:
            if ts < 0 or to >= s2o(ts): lines = ls; t0 = 0 if ts < 0 else s2o(ts)
        spr = hook_sprite(lines, 90, ("ПРОБЛЕМЫ",) if to >= s2o(28.9) else ())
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
def T(t, x, y, txt, size=64, col=INK, anchor="mm", dur=None, w=7): return E("text", t, x=x, y=y, txt=txt, size=size * 1.42, col=col, anchor=anchor, dur=dur or max(0.25, 0.045 * len(txt)), w=w)
def L(t, pts, col=INK, width=5, dur=0.45, arrow=False, seed=0): return E("line", t, pts=jitter(pts, seed, 0.8), col=col, width=width, dur=dur, arrow=arrow)
def C(t, cx, cy, rx, ry=None, col=RED, width=5, dur=0.45): return E("line", t, pts=jitter(circle_pts(cx, cy, rx, ry or rx), int(cx + cy), 1.2), col=col, width=width, dur=dur, arrow=False)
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
def scene_items(scene):
    o = s2o
    if scene == "P_GOOD":
        it = [T(o(32.9), 540, 50, "хороший вопрос", 50), T(o(38.9), 540, 130, "хорошие преобразования", 66, YEL),
              *PIN(o(41.3), 300, 260, 0.9), T(o(44.9), 560, 240, "Чиланзар", 72, INK)]
        for k, (t, txt) in enumerate([(53.2, "дом покрасили"), (54.3, "беседки"), (55.9, "благоустроили двор"), (59.7, "садик для детей")]):
            y = 370 + 105 * k; it += [*box(o(t), 150, y, o(t) + 0.45), T(o(t) + 0.1, 215, y, txt, 56, INK, "lm")]
        return it
    if scene == "P_SIDE":
        it = []
        for k, (x0, x1) in enumerate([(50, 330), (380, 690), (740, 1030)]):
            it += [RECT(o(67.3) + 0.12 * k, x0, 80, x1, 195, INK, 4, 0.5, seed=k), RECT(o(67.5) + 0.12 * k, x0 + 20, 600, x1 - 20, 700, INK, 4, 0.5, seed=10 + k)]
        it += [L(o(67.9), [(30, 215), (1050, 215)], INK, 5, 0.5, seed=31), L(o(67.9), [(30, 580), (1050, 580)], INK, 5, 0.5, seed=32), *DASH(o(68.3), 398, seed=40)]
        for k in range(4):
            it += [CAR(o(68.6) + 0.15 * k, -120 + 330 * k, 305, [BLUE, YEL, RED, BLUE][k], 1.0, 210, o(68.6)),
                   CAR(o(68.9) + 0.15 * k, 1100 - 330 * k, 490, [YEL, BLUE, BLUE, RED][k], 1.0, -180, o(68.9))]
        it += [PED(o(70.6), 540, 212, 0.8, YEL), T(o(71.6), 540, 735, "тротуаров нет!", 78, RED),
               C(o(78.2), 540, 205, 70, 60, RED, 5, 0.45), T(o(81.4), 540, 805, "без машины — небезопасно", 46, YEL)]
        return it
    if scene == "P_CARS":
        return [T(o(90.6), 540, 55, "наш город сделан…", 62), L(o(91.2), [(540, 130), (540, 760)], INK, 3, 0.5, seed=41),
                CAR(o(92.6), 270, 300, BLUE, 2.0), T(o(93.6), 270, 470, "для машин", 62, GRN), *V(o(94.0), 270, 590, 44),
                PED(o(94.3), 810, 300, 2.2, INK), T(o(94.6), 810, 470, "не для пешеходов", 44, RED), *X(o(95.2), 810, 590, 42)]
    if scene == "P_EURO":
        it = [T(o(98.6), 540, 40, "в Европе", 60, BLUE),
              RECT(o(97.2), 40, 100, 1040, 180, INK, 3, 0.5, seed=51), RECT(o(97.4), 40, 192, 1040, 262, GRN, 4, 0.5, seed=52),
              L(o(97.6), [(40, 280), (1040, 280)], INK, 5, 0.4, seed=53), *DASH(o(97.8), 375, seed=60), L(o(97.6), [(40, 470), (1040, 470)], INK, 5, 0.4, seed=54),
              RECT(o(97.9), 40, 488, 1040, 558, GRN, 4, 0.5, seed=55), RECT(o(98.0), 40, 570, 1040, 650, INK, 3, 0.5, seed=56)]
        for k in range(3):
            it += [CAR(o(98.2), 150 + 380 * k, 328, [BLUE, YEL, RED][k], 0.85, 150, o(98.2)), CAR(o(98.3), 300 + 380 * k, 422, [YEL, BLUE, BLUE][k], 0.85, -130, o(98.3))]
        for k in range(5):
            it += [PED(o(98.8) + 0.08 * k, 80 + 220 * k, 160, 0.55, INK, 55, o(98.8)), PED(o(98.9) + 0.08 * k, 180 + 220 * k, 630, 0.55, INK, -50, o(98.9))]
        it += [*BIKE(o(99.4), 300, 238, 0.6), *BIKE(o(99.6), 760, 534, 0.6),
               T(o(101.1), 270, 725, "тротуары", 56, YEL), *V(o(101.6), 270, 795, 24),
               T(o(103.2), 790, 725, "велодорожки", 56, GRN), *V(o(103.7), 790, 795, 24)]
        return it
    if scene == "P_TRAFFIC":
        it = [T(o(134.3), 540, 60, "пробки", 80, RED), L(o(132.9), [(30, 330), (1050, 330)], INK, 3, 0.4, seed=71), L(o(132.9), [(30, 470), (1050, 470)], INK, 3, 0.4, seed=72),
              L(o(132.8), [(30, 190), (1050, 190)], INK, 5, 0.4, seed=73), L(o(132.8), [(30, 610), (1050, 610)], INK, 5, 0.4, seed=74)]
        cols = [BLUE, YEL, RED, BLUE, YEL, BLUE, RED]
        for lane, y in enumerate((260, 400, 540)):
            for k in range(7):
                it.append(CAR(o(133.2) + 0.05 * (k + lane * 2), 60 + 160 * k + 40 * lane, y, cols[(k + lane) % 7], 0.85, 320 + 40 * lane, o(141.4), brake=True))
        it += [T(o(136.8), 540, 700, "= головная боль", 62, RED),
               L(o(143.8), [(370, 62), (710, 58)], GRN, 8, 0.3, seed=75), T(o(144.0), 540, 140, "без пробок", 48, GRN),
               T(o(145.8), 540, 780, "грамотный трафик", 64, GRN)]
        return it
    if scene == "P_CARE":
        return [T(o(107.9), 540, 55, "я надеюсь", 64), T(o(112.1), 540, 160, "на преобразования", 72, YEL),
                *HEART(o(113.9), 260, 370, 1.0), T(o(115.6), 260, 560, "о жителях", 52, INK),
                L(o(118.6), curve((400, 380), (590, 380), -50), INK, 5, 0.4, arrow=True, seed=81),
                *SHOE(o(119.9), 640, 450, 1.2, GRN, wide=True, dur=0.8), T(o(120.6), 820, 560, "мы — по обуви", 52, GRN),
                T(o(124.0), 540, 720, "комфортная обувь", 64, YEL)]
    return []
def box(t, x, y, tc):
    r = 30
    return [L(t, [(x - r, y - r), (x + r, y - r), (x + r, y + r), (x - r, y + r), (x - r, y - r)], INK, 4, 0.35, seed=int(y)), *V(tc, x + 6, y - 4, 30)]
ITEMS = {sc: [e for it in scene_items(sc) for e in (it if isinstance(it, list) else [it])] for sc in SPLITV}

TXTC = {}
def text_sprite(txt, size, col, w):
    key = (txt, size, col, w)
    if key not in TXTC:
        f = hand(size * SS, w); bb = f.getbbox(txt)
        im = Image.new("RGBA", (bb[2] - bb[0] + 20, bb[3] - bb[1] + 20 + int(size * 0.3 * SS)), (0, 0, 0, 0))
        ImageDraw.Draw(im).text((10 - bb[0], 10 - bb[1]), txt, font=f, fill=col + (255,))
        TXTC[key] = im
    return TXTC[key]
PAPER_TEX = None
def paper_base():
    global PAPER_TEX
    if PAPER_TEX is None:
        r = np.random.default_rng(3)
        n = r.normal(0, 6, (CH_ * SS, PW * SS)).astype(np.float32)
        n += cv2.resize(r.normal(0, 5, (CH_ * SS // 24, PW * SS // 24)).astype(np.float32), (PW * SS, CH_ * SS), interpolation=cv2.INTER_CUBIC)
        sp = (r.random((CH_ * SS, PW * SS)) > 0.997).astype(np.float32) * 28
        arr = np.clip(np.array(PAPER, np.float32)[None, None] + (n + sp)[..., None], 0, 255).astype(np.uint8)
        PAPER_TEX = Image.fromarray(arr, "RGB")
    return PAPER_TEX.copy()
CHALK = None
def chalk_mask():
    global CHALK
    if CHALK is None:
        r = np.random.default_rng(11); n = r.random((CH_ * SS, PW * SS)).astype(np.float32)
        n = cv2.GaussianBlur(n, (0, 0), 0.8); n = (n - n.min()) / (n.max() - n.min())
        CHALK = np.clip(0.62 + 0.55 * n, 0, 1)
    return CHALK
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
    al = np.array(lay.getchannel("A"), np.float32) * chalk_mask()
    lay.putalpha(Image.fromarray(al.astype(np.uint8)))
    canvas = lay.resize((PW, CH_), Image.LANCZOS)
    content = canvas.resize((int(PW * PSC), int(CH_ * PSC)), Image.LANCZOS)
    base = paper_base().resize((PW, PH), Image.LANCZOS).convert("RGBA")
    base.alpha_composite(content, (int(PW * (1 - PSC) / 2), 14))
    return np.array(base.convert("RGB"))

# ---------------- end card ----------------
LOGO = Image.open("/home/user/rieker-montaj/projects/gm/assets/rieker_circle.png").convert("RGBA")
def end_card(te):
    pb = paper_base().resize((W, CH_), Image.LANCZOS)
    full = Image.new("RGB", (W, H), PAPER)
    for k in range(3): full.paste(pb, (0, k * CH_))
    d = ImageDraw.Draw(full)
    for x in (70, 1010): d.line([(x, 0), (x, H)], fill=(225, 225, 220), width=6)
    off = (te * 420) % 260
    for y in np.arange(-260, H, 260):
        yy = y + off
        if yy > 1260: d.rectangle([530, yy, 550, yy + 130], fill=YEL)
    full = full.convert("RGBA")
    k = spring(te / 0.8); ls = int(340 * (0.7 + 0.3 * k)); lg = LOGO.resize((ls, ls), Image.LANCZOS)
    if te < 0.3: lg.putalpha(lg.getchannel("A").point(lambda v: int(v * te / 0.3)))
    full.alpha_composite(lg, (W // 2 - ls // 2, 560 - ls // 2))
    for t0, y, txt, size, col in [(0.35, 880, "много ходить —", 96, INK), (0.75, 1000, "без дискомфорта", 108, YEL), (1.2, 1150, "Rieker", 120, RED)]:
        p = (te - t0) / 0.5
        if p > 0:
            spr = text_sprite(txt, size, col, 7).resize((0, 0)) if False else text_sprite(txt, size, col, 7)
            spr = spr.resize((spr.size[0] // SS, spr.size[1] // SS), Image.LANCZOS); cw = int(spr.size[0] * eo(p, 1.6))
            part = spr.crop((0, 0, max(cw, 1), spr.size[1])); full.alpha_composite(part, (W // 2 - spr.size[0] // 2, y - spr.size[1] // 2))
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
            pscene = sc if sc.startswith("P_") else (segs[si + 1]["scene"] if si + 1 < len(segs) and segs[si + 1]["scene"].startswith("P_") and to > s["o"] + s["n"] / FPS - TR else
                                                     segs[si - 1]["scene"] if si > 0 else sc)
            pa_ = draw_paper(pscene, to)
            for s2 in segs[1:]:
                i2 = segs.index(s2); A2, B2 = segs[i2 - 1]["scene"], s2["scene"]
                if A2 != B2 and A2.startswith("P_") and B2.startswith("P_") and abs(to - s2["o"]) < 0.2:
                    w2 = sm((to - s2["o"] + 0.2) / 0.4)
                    pa_ = (draw_paper(A2, to).astype(np.float32) * (1 - w2) + draw_paper(B2, to).astype(np.float32) * w2).astype(np.uint8)
            pap = Image.fromarray(pa_); y0 = int(round(py))
            sh = Image.new("L", (W, 40), 0); ImageDraw.Draw(sh).rectangle([0, 20, W, 40], fill=90)
            img.paste((0, 0, 0), (0, y0 - 30), sh.filter(ImageFilter.GaussianBlur(10)))
            img.paste(pap.crop((0, 0, W, min(PH, H - y0))), (0, y0))
            ImageDraw.Draw(img).rectangle([0, y0, W, y0 + 7], fill=YEL)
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
