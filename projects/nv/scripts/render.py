"""Rieker R-evolution reel renderer.
FULL scenes: whole frame, big glowing yellow words (hook: behind the person via matte).
SPLIT scenes: video on top, cream paper below with hand-drawn animated diagrams.
usage: render.py out.mp4 [t0 t1]   (output seconds, 1x speed; final is sped up 1.15x)"""
import sys, json, math, subprocess, os
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont, ImageFilter

FPS = 25; W, H = 1080, 1920; DW, DH = 1620, 2880          # decode size (rotated 2160x3840 * 0.75)
PANEL_Y = 990; END = 2.6; PSC = 0.8   # paper content scale (keeps drawings in the safe zone)
OUT = sys.argv[1]
RANGE = (float(sys.argv[2]), float(sys.argv[3])) if len(sys.argv) > 3 else None
INTER = "/usr/share/fonts/opentype/inter/"
def inter(n, s): return ImageFont.truetype(INTER + n, int(s))
HAND = "/home/user/rieker-montaj/projects/nv/fonts/Caveat-700.ttf"; HAND5 = "/home/user/rieker-montaj/projects/nv/fonts/Caveat-500.ttf"
def hand(s, w=7): return ImageFont.truetype(HAND if w == 7 else HAND5, int(s))
INK = (34, 32, 30); RED = (208, 58, 48); GRN = (38, 150, 84); PAPER = (242, 237, 227)
YEL = (255, 214, 26); YEL2 = (214, 160, 0)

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
FULLV = dict(s=W / DW * 1.04, cx=0.5, cy=0.5, oy=960)
SPLITV = {"P_PAIN": 1, "P_FOOT": 1, "P_LIGHT": 1, "P_VS": 1, "P_CHECK": 1}
VK = {  # scene: [(src_t, zoom, cx, cy)]  fractions of the rotated frame
    "P_PAIN": [(13.0, 1.22, 0.50, 0.47), (16.7, 1.22, 0.50, 0.47), (17.3, 1.38, 0.50, 0.41)],
    "P_FOOT": [(27.0, 1.0, 0.50, 0.75), (37.3, 1.0, 0.50, 0.75), (37.9, 1.15, 0.52, 0.60)],
    "P_LIGHT": [(54.0, 1.0, 0.50, 0.75), (56.3, 1.0, 0.50, 0.75), (56.9, 1.18, 0.50, 0.46)],
    "P_VS": [(80.0, 1.38, 0.50, 0.40), (92.6, 1.38, 0.50, 0.40), (93.3, 1.18, 0.50, 0.45)],
    "P_CHECK": [(96.0, 1.18, 0.50, 0.45), (97.6, 1.18, 0.50, 0.45), (98.3, 1.08, 0.50, 0.62), (100.9, 1.08, 0.50, 0.62), (101.6, 1.38, 0.50, 0.39)],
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
    v = dict(FULLV); v["s"] *= breath(to)
    if scene == "HOOK": v["s"] *= 1.0 + 0.05 * eo(to / 7.0, 2)       # slow push-in on the hook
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
    bl = cv2.GaussianBlur(fr, (0, 0), 1.1)
    return cv2.addWeighted(fr, 1.55, bl, -0.55, 0)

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
        if not os.path.exists("cache/masks/raw_6.80.npz"): return None
        MK = np.load("cache/masks/raw_6.80.npz"); MK_F0 = int(MK["f0"]); MK_M = MK["m"]
    i = round(src_t * FPS) - MK_F0
    if i < 0 or i >= len(MK_M): return None
    return MK_M[i]

# ---------------- words / small captions ----------------
FIX = {"реки": "Rieker", "рикер": "Rieker", "revolution": "R-evolution"}
DROP = {"вот", "рда", "да"}
asr = json.load(open("cache/asr.json")); WORDS = []
for sg in asr:
    for a, b, w in sg["w"]:
        k = w.strip().strip(".,!?…").lower()
        if not k or k in DROP: continue
        WORDS.append([a, b, FIX.get(k, k), w.strip()[-1:] in ".?!"])
for w in WORDS:
    if w[2] == "нереально": w[2] = "нереальная"
    if w[2] == "годом": w[2] = "годом"
    if w[2] in ("новым",) : w[2] = "Новым"
    if w[2] == "rieker": w[2] = "Rieker"
def kept(t):
    return any(s["a"] - 0.02 <= t <= s["b"] for s in segs)
YO = {"подъем": "подъём", "легкая": "лёгкая", "еще": "ещё", "все": "всё"}
for w in WORDS:
    if w[2] in YO and not (w[2] == "все" and True): w[2] = YO[w[2]]
CAPTXT = [(7.10, "широкая нога"), (8.30, "и высокий подъём"), (9.64, "и на самом деле"), (11.06, "это такая боль"), (12.30, "дичайшая"),
 (13.76, "когда ты не можешь"), (15.38, "подобрать себе обувь"), (17.20, "Rieker"), (17.98, "он решает эту проблему"),
 (27.44, "я и сам сейчас"), (29.52, "в обуви Rieker R-evolution"), (31.32, "смотрите"), (31.66, "широкая достаточно нога"), (34.16, "большой подъём"),
 (35.58, "я узкую обувь"), (37.42, "одеть не могу"), (42.60, "и у меня нога"), (44.14, "отдыхает"), (45.76, "отдыхает"),
 (55.09, "и плюс ещё"), (56.79, "какой она"), (57.15, "очень лёгкая"), (58.68, "нереальная"),
 (80.52, "вот такую обувь"), (82.10, "я не могу одевать"), (83.30, "у меня нога"), (84.30, "начинает болеть"), (85.78, "у меня начинает"),
 (87.44, "всё сжимать"), (88.76, "и я себя очень"), (90.50, "чувствую дискомфортно"), (91.74, "но в обуви Rieker"), (94.56, "у меня такой проблемы"),
 (95.62, "нет от слова"), (96.60, "совсем"), (97.00, "и я искренне"), (100.44, "вам рекомендую"), (101.60, "прийти померить"), (103.80, "взять"),
 (105.02, "90 дней гарантия"), (107.70, "немецкое качество"), (124.81, "все деньги"), (125.69, "которые вы вложите"), (127.37, "они полностью"),
 (128.46, "окупятся"), (130.43, "до новых встреч"), (131.41, "в магазине Rieker"), (132.71, "с Новым годом"), (134.41, "всех благ")]
CH = []
for i, (t0, txt) in enumerate(CAPTXT):
    tn = CAPTXT[i + 1][0] if i + 1 < len(CAPTXT) else t0 + 1.5
    ws = txt.split(); o0 = s2o(t0); on = min(s2o(tn), o0 + 2.2) if s2o(tn) > o0 else o0 + 1.2
    times = []; cand = [w for w in WORDS if t0 - 0.12 <= w[0] < tn]
    for k_, w in enumerate(ws):
        m = next((c for c in cand if c[2].lower()[:4] == w.lower()[:4]), None)
        times.append(s2o(m[0]) if m else o0 + (on - o0) * k_ / len(ws))
        if m: cand = cand[cand.index(m) + 1:]
    times = [max(times[k_], times[k_ - 1]) if k_ else o0 for k_ in range(len(times))]
    CH.append([[times[k_], on if k_ == len(ws) - 1 else times[k_ + 1], w, False] for k_, w in enumerate(ws)])
if os.environ.get("CAPS"):
    for c in CH: print(round(c[0][0], 2), " ".join(x[2] for x in c))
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
def big_sprite(lines, size):
    key = (tuple(lines), size)
    if key in BIGC: return BIGC[key]
    f = bigfont(size)
    while max(f.getlength(l) for l in lines) > 1000 and size > 60: size -= 6; f = bigfont(size)
    lh = int(size * 0.92); pad = 60; wmax = int(max(f.getlength(l) for l in lines))
    im = Image.new("RGBA", (wmax + 2 * pad, lh * len(lines) + 2 * pad), (0, 0, 0, 0))
    mask = Image.new("L", im.size, 0); d = ImageDraw.Draw(mask)
    for n, l in enumerate(lines):
        d.text((pad + (wmax - f.getlength(l)) / 2, pad + n * lh - int(size * 0.2)), l, font=f, fill=255)
    # extrusion
    ext = Image.new("RGBA", im.size, (0, 0, 0, 0))
    for k in range(10, 0, -1):
        e = Image.new("RGBA", im.size, (int(150 - 6 * k), int(95 - 5 * k), 0, 255)); ext.paste(e, (0, k), mask)
    glow = Image.new("RGBA", im.size, YEL + (0,)); glow.putalpha(mask.filter(ImageFilter.GaussianBlur(22)).point(lambda v: int(v * 0.85)))
    face = Image.new("RGBA", im.size, (0, 0, 0, 0))
    grad = np.zeros((im.size[1], im.size[0], 4), np.uint8)
    g = np.linspace(0, 1, im.size[1])[:, None]
    for c, (u, v) in enumerate(zip((255, 248, 140), YEL)): grad[..., c] = (u * (1 - g) + v * g).astype(np.uint8)
    grad[..., 3] = np.array(mask)
    face = Image.fromarray(grad, "RGBA")
    out = Image.alpha_composite(Image.alpha_composite(glow, ext), face)
    BIGC[key] = out; return out
BIG = [  # (scene, src time in, src time out, lines, size, y, behind_person)
    ("HOOK", 6.80, 8.62, ["ШИРОКАЯ", "НОГА?"], 210, 560, True),
    ("HOOK", 8.62, 11.55, ["ВЫСОКИЙ", "ПОДЪЁМ?"], 200, 560, True),
    ("HOOK", 11.55, 14.0, ["БОЛЬ"], 330, 560, True),
    ("FULL_REST", 43.9, 47.2, ["ОТДЫХАЕТ"], 170, 760, False),
    ("FULL_PAY", 125.1, 128.3, ["ВСЕ", "ДЕНЬГИ"], 190, 1180, False),
    ("FULL_PAY", 128.3, 129.3, ["ОКУПЯТСЯ"], 170, 1180, False),
    ("FULL_BYE", 132.9, 135.7, ["С НОВЫМ", "ГОДОМ!"], 180, 1180, False),
]
def big_layers(to):
    """returns list of (sprite RGBA, x, y, behind)"""
    out = []
    for sc, a, b, lines, size, y, behind in BIG:
        t0, t1 = s2o(a), s2o(b)
        if sc == "HOOK" and a == 6.80: t0 = -1
        if not (t0 <= to < t1 + 0.0): continue
        p = to - t0; q = t1 - to
        spr = big_sprite(lines, size)
        k = 0.78 + 0.22 * spring(p / 0.9) if t0 >= 0 else 1.0
        k *= 1.0 + 0.02 * p
        a_ = sm(p / 0.15) * sm(q / 0.12) if t0 >= 0 else sm(q / 0.12)
        w_, h_ = int(spr.size[0] * k), int(spr.size[1] * k)
        s2 = spr.resize((w_, h_), Image.BILINEAR)
        if a_ < 1: s2.putalpha(s2.getchannel("A").point(lambda v: int(v * a_)))
        out.append((s2, int(W / 2 - w_ / 2), int(y - h_ / 2), behind))
    return out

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
    def __init__(s, kind, t, **k): s.kind = kind; s.t = t; s.k = k
def T(t, x, y, txt, size=64, col=INK, anchor="mm", dur=None, w=7): return E("text", t, x=x, y=y, txt=txt, size=size * 1.1, col=col, anchor=anchor, dur=dur or max(0.25, 0.045 * len(txt)), w=w)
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

def scene_items(scene):
    o = s2o
    if scene == "P_PAIN":
        return [T(o(13.76), 540, 70, "широкая нога + высокий подъём", 58),
                *SHOE(o(14.2), 90, 330, 1.15, RED, wide=False), T(o(15.0), 265, 400, "узкая обувь", 56, RED),
                *X(o(15.4), 265, 270, 46),
                L(o(16.6), curve((440, 250), (650, 250), -60), INK, 5, 0.4, arrow=True, seed=4),
                C(o(17.25), 850, 240, 150, 105, GRN, 6, 0.55), T(o(17.3), 850, 240, "Rieker", 90, GRN),
                T(o(18.35), 850, 400, "решает проблему", 56, GRN), *V(o(18.9), 850, 520, 40),
                L(o(18.4), [(110, 640), (970, 640)], INK, 3, 0.5, seed=9)]
    if scene == "P_FOOT":
        return [T(o(29.8), 300, 70, "я и сам в Rieker R-evolution", 54),
                *SHOE(o(30.3), 215, 560, 2.15, INK, wide=True, dur=1.1),
                L(o(31.7), [(215, 650), (865, 650)], RED, 5, 0.45, seed=21), L(o(31.7), [(215, 650), (240, 625)], RED, 5, 0.1, seed=22),
                L(o(31.7), [(215, 650), (240, 655)], RED, 5, 0.1, seed=23), L(o(32.0), [(865, 650), (840, 635)], RED, 5, 0.1, seed=24),
                L(o(32.0), [(865, 650), (840, 665)], RED, 5, 0.1, seed=25),
                T(o(32.2), 540, 715, "широкая нога", 64, RED),
                L(o(34.2), [(690, 330), (690, 170)], GRN, 6, 0.35, seed=26), L(o(34.4), [(690, 170), (668, 200)], GRN, 6, 0.1, seed=27),
                L(o(34.4), [(690, 170), (712, 200)], GRN, 6, 0.1, seed=28),
                T(o(34.6), 880, 140, "высокий подъём", 58, GRN),
                T(o(36.3), 540, 770, "узкую обувь — не могу", 54, INK)]
    if scene == "P_LIGHT":
        return [T(o(56.0), 540, 80, "плюс ещё", 60),
                T(o(57.6), 540, 330, "очень лёгкая", 150, GRN, dur=0.6),
                L(o(58.3), curve((170, 440), (910, 440), 18), GRN, 6, 0.4, seed=31),
                T(o(58.7), 540, 580, "нереально!", 96, RED),
                C(o(59.2), 540, 580, 260, 85, RED, 5, 0.5)]
    if scene == "P_VS":
        return [L(o(81.0), [(540, 40), (540, 690)], INK, 3, 0.6, seed=41),
                T(o(81.38), 270, 90, "узкая классика", 60, RED), *X(o(82.7), 270, 200, 40),
                T(o(84.3), 270, 330, "• болит", 66, RED), T(o(86.6), 270, 450, "• сжимает", 66, RED),
                T(o(90.5), 270, 570, "• дискомфорт", 66, RED),
                T(o(93.0), 810, 90, "Rieker", 84, GRN), *V(o(94.4), 810, 215, 42),
                T(o(95.2), 810, 340, "проблемы нет", 66, GRN),
                T(o(96.3), 810, 470, "от слова", 60, GRN), T(o(96.6), 810, 570, "совсем!", 80, GRN),
                C(o(96.75), 810, 570, 150, 62, GRN, 5, 0.45)]
    if scene == "P_CHECK":
        return [T(o(100.6), 540, 80, "искренне рекомендую", 62),
                *box(o(101.5), 150, 250, o(103.0)), T(o(101.6), 230, 250, "прийти померить", 72, INK, "lm"),
                *box(o(104.9), 150, 400, o(106.7)), T(o(105.0), 230, 400, "90 дней гарантия", 72, INK, "lm"),
                C(o(105.4), 290, 400, 70, 52, RED, 5, 0.4),
                *box(o(107.6), 150, 550, o(109.4)), T(o(107.7), 230, 550, "немецкое качество", 72, INK, "lm")]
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
        r = np.random.default_rng(3); n = r.normal(0, 4, (CH_ * SS // 4, PW * SS // 4)).astype(np.float32)
        n = cv2.resize(cv2.GaussianBlur(n, (0, 0), 1.2), (PW * SS, CH_ * SS))
        arr = np.clip(np.array(PAPER, np.float32)[None, None] + n[..., None], 0, 255).astype(np.uint8)
        PAPER_TEX = Image.fromarray(arr, "RGB")
    return PAPER_TEX.copy()
def draw_paper(scene, to, wipe=1.0):
    img = paper_base(); d = ImageDraw.Draw(img)
    for e in ITEMS.get(scene, []):
        p = (to - e.t) / e.k["dur"]
        if p <= 0: continue
        if e.kind == "line":
            r = polyline_partial(d, e.k["pts"], eo(p, 2), e.k["col"], e.k["width"])
            if e.k["arrow"] and p >= 1 and r is not None:
                pts = np.array(e.k["pts"]); tip = pts[-1]; dv = pts[-1] - pts[-4]; dv /= np.linalg.norm(dv) + 1e-9; nv = np.array([-dv[1], dv[0]])
                for sgn in (1, -1):
                    q = tip - dv * 26 + nv * 16 * sgn
                    d.line([tuple(tip * SS), tuple(q * SS)], fill=e.k["col"], width=int(e.k["width"] * SS))
        else:
            spr = text_sprite(e.k["txt"], e.k["size"], e.k["col"], e.k["w"])
            reveal = eo(p, 1.6); cw = int(spr.size[0] * min(1, reveal))
            if cw <= 0: continue
            part = spr.crop((0, 0, cw, spr.size[1]))
            x, y = e.k["x"] * SS, e.k["y"] * SS; sw, sh = spr.size
            x0 = x - sw / 2 if e.k["anchor"] == "mm" else x
            img.paste(part, (int(x0), int(y - sh / 2 + e.k["size"] * 0.12 * SS)), part)
    canvas = img.resize((PW, CH_), Image.LANCZOS)
    content = canvas.resize((int(PW * PSC), int(CH_ * PSC)), Image.LANCZOS)
    base = paper_base().resize((PW, PH), Image.LANCZOS)
    base.paste(content, (int(PW * (1 - PSC) / 2), 10))
    return np.array(base)

# ---------------- end card ----------------
LOGO = Image.open("/home/user/rieker-montaj/projects/gm/assets/rieker_circle.png").convert("RGBA")
def end_card(te):
    pb = paper_base(); full = Image.new("RGB", (W * SS, H * SS), PAPER)
    full.paste(pb, (0, 0)); full.paste(pb, (0, CH_ * SS)); full.paste(pb, (0, 2 * CH_ * SS))
    d = ImageDraw.Draw(full)
    k = spring(te / 0.8); ls = int(360 * SS * (0.7 + 0.3 * k)); lg = LOGO.resize((ls, ls), Image.LANCZOS)
    if te < 0.3: lg.putalpha(lg.getchannel("A").point(lambda v: int(v * te / 0.3)))
    full.paste(lg, (W * SS // 2 - ls // 2, 560 * SS - ls // 2), lg)
    for t0, y, txt, size, col in [(0.35, 900, "до встречи в магазине", 92, INK), (0.75, 1030, "Rieker", 130, RED), (1.2, 1250, "С Новым годом!", 110, GRN)]:
        p = (te - t0) / 0.5
        if p > 0:
            spr = text_sprite(txt, size, col, 7); cw = int(spr.size[0] * eo(p, 1.6))
            part = spr.crop((0, 0, max(cw, 1), spr.size[1])); full.paste(part, (W * SS // 2 - spr.size[0] // 2, y * SS - spr.size[1] // 2), part)
    p = (te - 1.6) / 0.5
    if p > 0: polyline_partial(d, curve((330, 1335), (750, 1335), 14), eo(p, 2), GRN, 6)
    return np.array(full.resize((W, H), Image.LANCZOS))

# ---------------- source decode ----------------
def decoder(a):
    f0 = round(a * FPS)
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-ss", f"{f0 / FPS:.3f}", "-i", "src/raw.mp4", "-vf", f"transpose=1,scale={DW}:{DH}:flags=lanczos",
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
        f32 = fr.astype(np.float32) * (VIGH if sc == "HOOK" else VIG)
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
