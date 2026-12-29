"""Two-pass renderer: pass 1 decodes the 4K source and writes graded layout composites
(MAN / SPLIT) into a disk memmap; pass 2 adds transitions, dark scenes, captions, end card,
grain, and pipes frames to ffmpeg."""
import sys, json, math, subprocess, os
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont, ImageFilter
sys.path.insert(0, "plan"); from plan import G, END_CARD, GIRL_LISTEN, BROLL
SEGS = [tuple(x) for x in json.load(open("plan/segs.json"))]

FPS = 25; W, H = 1080, 1920
SRCDIM = {"girl": (3840, 2160), "tim": (2160, 3840)}   # tim is rotated 90° cw on decode
XF = 4                     # dissolve half-width in frames
OUT = sys.argv[1] if len(sys.argv) > 1 else "out/test.mp4"
RANGE = (float(sys.argv[2]), float(sys.argv[3])) if len(sys.argv) > 3 else None
SCALE = float(os.environ.get("PREV", "1"))   # preview downscale
LIME = (214, 245, 58); LIME2 = (176, 222, 30); WHITE = (255, 255, 255)
F = "/usr/share/fonts/opentype/inter/"
def font(n, s): return ImageFont.truetype(F + n, int(s))
SERIF = "/usr/share/fonts/truetype/freefont/FreeSerifItalic.ttf"
def serif(s): return ImageFont.truetype(SERIF, int(s))

# ---------------- timeline ----------------
segs = []; acc = 0.0
for src, a, b, m in SEGS:
    n = round((b - a) * FPS); segs.append(dict(src=src, a=a, b=b, mode=m, o=acc, n=n)); acc += n / FPS
CUT_END = acc; TOTAL = CUT_END + END_CARD; NF = round(TOTAL * FPS)
for i, s in enumerate(segs):
    s["cont_prev"] = i > 0 and segs[i-1]["src"] == s["src"] and abs(segs[i-1]["b"] - s["a"]) < 1e-6
def src2out(src, t):
    for s in segs:
        if s["src"] == src and s["a"] - 1e-6 <= t < s["b"] + 1e-6: return s["o"] + (t - s["a"])
    cand = [s for s in segs if s["src"] == src]
    best = min(cand, key=lambda s: min(abs(t - s["a"]), abs(t - s["b"])))
    return best["o"] if abs(t - best["a"]) < abs(t - best["b"]) else best["o"] + best["n"] / FPS
def seg_at(to):
    for i, s in enumerate(segs):
        if s["o"] <= to < s["o"] + s["n"] / FPS: return i
    return None

# ---------------- faces ----------------
def track(path, key):
    fr = json.load(open(path))
    ts = np.array([o["t"] for o in fr]); v = np.array([o[key][:2] if o[key] else [np.nan, np.nan] for o in fr], float)
    for c in range(2):
        m = ~np.isnan(v[:, c]); v[:, c] = np.interp(ts, ts[m], v[m, c])
    k = 7; pad = np.pad(v, ((k//2, k//2), (0, 0)), mode="edge")
    med = np.array([np.median(pad[i:i+k], 0) for i in range(len(v))])
    q = 6; pad = np.pad(med, ((q, q), (0, 0)), mode="edge")
    sm = np.array([pad[i:i+2*q+1].mean(0) for i in range(len(v))])
    return lambda t: (float(np.interp(t, ts, sm[:, 0])), float(np.interp(t, ts, sm[:, 1])))
FACE_T = track("plan/faces_tim.json", "M")
FACE_GG = FACE_GM = (lambda t: (0.0, 0.0))

def zoom(to): return 1.035 + 0.03 * (0.5 - 0.5 * math.cos(2 * math.pi * to / 18))

# ---------------- grade ----------------
x = np.arange(256) / 255.0
base = 0.025 + x * 0.955                                   # slight black lift
base = base + 0.035 * np.sin(np.pi * x) * (x - 0.5) * 2    # very gentle S
base = np.where(base > 0.86, 0.86 + (base - 0.86) * 0.75, base)
LUT = np.stack([np.clip(base * 0.985, 0, 1), np.clip(base * 1.0, 0, 1), np.clip(base * 1.012 + 0.004, 0, 1)], 1)
LUT = (LUT * 255).astype(np.uint8)
HUE = np.arange(180)
# hue-dependent saturation: tame reds/magentas (sofa, skin redness), keep rest natural
SATM = np.ones(180, np.float32) * 0.96
red = np.minimum(np.abs(HUE - 0), np.abs(HUE - 180)).astype(np.float32)
SATM -= 0.20 * np.clip(1 - red / 12, 0, 1)                 # pure reds
SATM -= 0.08 * np.clip(1 - np.abs(HUE - 12) / 8, 0, 1)     # red-orange skin cast
def grade(img):
    out = np.empty_like(img)
    for c in range(3): out[..., c] = LUT[img[..., c], c]
    hsv = cv2.cvtColor(out, cv2.COLOR_RGB2HSV)
    s = hsv[..., 1].astype(np.float32) * SATM[hsv[..., 0]]
    hsv[..., 1] = np.clip(s, 0, 255).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
yy, xx = np.mgrid[0:H, 0:W]
VIG = (1 - 0.14 * np.clip(((xx - W/2)**2 / (W*0.62)**2 + (yy - H/2)**2 / (H*0.60)**2) - 0.35, 0, 1) ** 1.3).astype(np.float32)[..., None]

# ---------------- layout composites ----------------
def crop(img, cx, cy_frac_face, fy, h, ratio, ow, oh):
    SH_, SW_ = img.shape[:2]
    w = h * ratio
    if w > SW_: w = SW_; h = w / ratio
    x0 = min(max(cx - w / 2, 0), SW_ - w); y0 = min(max(fy - cy_frac_face * h, 0), SH_ - h)
    M = np.float32([[ow / w, 0, -x0 * ow / w], [0, oh / h, -y0 * oh / h]])
    return cv2.warpAffine(img, M, (ow, oh), flags=cv2.INTER_AREA if ow / w < 1 else cv2.INTER_CUBIC)
GIRL_PANELS = []          # girl listening shot (top panel for SPLIT_M), filled in pass 1
def comp(img, src, mode, st, to, k):
    z = zoom(to)
    if mode == "MAN":                      # tim vertical close-up
        fx, fy = FACE_T(st); h = 3840 / z
        return crop(img, fx, 0.26, fy, h, 9 / 16, W, H)
    if mode == "SPLIT_G":                  # both from the wide girl clip
        gx, gy = FACE_GG(st); mx, my = FACE_GM(st); h = 1330 / z
        top = crop(img, gx + 70, 0.44, gy, h, W / 960, W, 960)
        bot = crop(img, mx - 70, 0.44, my, h, W / 960, W, 960)
        return np.concatenate([top, (bot * 0.82).astype(np.uint8)], 0)
    # SPLIT_M: girl listening on top (ping-pong of her listening shot), Timur close-up below
    n = len(GIRL_PANELS); i = k % (2 * n - 2); i = i if i < n else 2 * n - 2 - i
    top = (GIRL_PANELS[i] * 0.82).astype(np.uint8)
    fx, fy = FACE_T(st); h = 1900 / z
    bot = crop(img, fx, 0.40, fy, h, W / 960, W, 960)
    return np.concatenate([top, bot], 0)

# ---------------- pass 1 plan: which (src frame, mode) each out frame needs ----------------
LIVE = ("MAN", "SPLIT_G", "SPLIT_M")
def needs(k):
    """list of (weight, mode, (src, frame)) for the base video at out frame k."""
    to = k / FPS
    if to >= CUT_END: return [(1.0, "END", None)]
    i = seg_at(to); s = segs[i]; j = k - round(s["o"] * FPS)
    def one(seg, jj):
        jj = min(max(jj, 0), seg["n"] - 1); return (seg["mode"], (seg["src"], round(seg["a"] * FPS) + jj))
    nb = None
    if j < XF and i > 0: nb = (i - 1, i, XF + j)
    elif j >= s["n"] - XF and i < len(segs) - 1: nb = (i, i + 1, j - (s["n"] - XF))
    if nb:
        A, B, p = segs[nb[0]], segs[nb[1]], nb[2]
        w = (p + 0.5) / (2 * XF); w = w * w * (3 - 2 * w)
        if B["cont_prev"]:
            src = (s["src"], round(s["a"] * FPS) + j)
            if A["mode"] == B["mode"]: return [(1.0, A["mode"], src)]
            return [(1 - w, A["mode"], src), (w, B["mode"], src)]
        mA, fA = one(A, k - round(A["o"] * FPS)); mB, fB = one(B, k - round(B["o"] * FPS))
        return [(1 - w, mA, fA), (w, mB, fB)]
    return [(1.0, s["mode"], (s["src"], round(s["a"] * FPS) + j))]

frames = range(NF) if not RANGE else range(round(RANGE[0] * FPS), round(RANGE[1] * FPS))
PLAN = {k: needs(k) for k in frames}
want = {}
for k, lst in PLAN.items():
    for w, m, sf in lst:
        if m in LIVE: want.setdefault(sf, {}).setdefault(m, k)
keys = sorted({(sf, m) for sf, v in want.items() for m in v})
slots = {key: n for n, key in enumerate(keys)}
SKIP1 = os.environ.get("SKIP1") == "1"
mm = np.load("cache/base.npy", mmap_mode="r") if SKIP1 else np.lib.format.open_memmap("cache/base.npy", mode="w+", dtype=np.uint8, shape=(max(1, len(keys)), H, W, 3))
def decode(src, f0, f1):
    SW_, SH_ = SRCDIM[src]
    vf = ["-vf", "transpose=1"] if src == "tim" else []
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-ss", f"{f0 / FPS:.3f}", "-i", f"src/{src}.mp4", *vf, "-frames:v", str(f1 - f0 + 1),
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE, bufsize=SW_ * SH_ * 3)
    for f in range(f0, f1 + 1):
        b = p.stdout.read(SW_ * SH_ * 3)
        if len(b) < SW_ * SH_ * 3: break
        yield f, np.frombuffer(b, np.uint8).reshape(SH_, SW_, 3)
    p.stdout.close(); p.wait()
# girl listening panels first (needed by SPLIT_M)
g0, g1 = round(GIRL_LISTEN[0] * FPS), round(GIRL_LISTEN[1] * FPS)
for f, img in (decode("girl", g0, g1) if g1 > g0 else []):
    gx, gy = FACE_GG(f / FPS); GIRL_PANELS.append(grade(crop(img, gx + 70, 0.30, gy, 1330 / 1.05, W / 960, W, 960)))
for src in (() if SKIP1 else ("girl", "tim")):
    fr_ = sorted(sf[1] for sf in want if sf[0] == src)
    if not fr_: continue
    for f, img in decode(src, fr_[0], fr_[-1]):
        if (src, f) not in want: continue
        for m, k in want[(src, f)].items():
            c = comp(img, src, m, f / FPS, k / FPS, k)
            if m == "SPLIT_M":   # girl panel already graded; grade only Timur's panel
                c[960:] = grade(c[960:]); mm[slots[((src, f), m)]] = c
            else: mm[slots[((src, f), m)]] = grade(c)
print("pass1 done", len(keys), file=sys.stderr)

# ---------------- graphics helpers ----------------
def ease_out(t, p=5): t = min(max(t, 0), 1); return 1 - (1 - t) ** p
def smooth(t): t = min(max(t, 0), 1); return t * t * (3 - 2 * t)
def spring(t, z=0.55, f=2.2):
    if t <= 0: return 0.0
    if t >= 1.6: return 1.0
    w = 2 * math.pi * f; return 1 - math.exp(-z * w * t) * math.cos(w * math.sqrt(1 - z * z) * t)

def text_w(fnt, s): b = fnt.getbbox(s); return b[2] - b[0]

BIG_CACHE = {}
def big_word_img(text, size):
    key = (text, size)
    if key in BIG_CACHE: return BIG_CACHE[key]
    fnt = font("InterDisplay-Black.otf", size)
    lines = text.split(" ")
    # wrap into <=2 lines that fit 940px
    if text_w(fnt, text) > 940 and len(lines) > 1:
        best = None
        for c in range(1, len(lines)):
            a, b = " ".join(lines[:c]), " ".join(lines[c:])
            m = max(text_w(fnt, a), text_w(fnt, b))
            if best is None or m < best[0]: best = (m, [a, b])
        lines = best[1]
    else: lines = [text]
    while max(text_w(fnt, l) for l in lines) > 960 and size > 60:
        size -= 6; fnt = font("InterDisplay-Black.otf", size)
    lh = int(size * 0.98); pad = 40
    wmax = max(text_w(fnt, l) for l in lines)
    im = Image.new("RGBA", (wmax + 2 * pad, lh * len(lines) + 2 * pad), (0, 0, 0, 0))
    mask = Image.new("L", im.size, 0); d = ImageDraw.Draw(mask)
    dots = []
    for n, l in enumerate(lines):
        lw = text_w(fnt, l) ; x0 = pad + (wmax - lw) // 2 - fnt.getbbox(l)[0]; y0 = pad + n * lh - int(size * 0.18)
        d.text((x0, y0), l, font=fnt, fill=255)
        if n == len(lines) - 1: dots.append((x0 + text_w(fnt, l) + fnt.getbbox(l)[0], y0))
    # vertical gradient white -> lime
    g = np.linspace(0, 1, im.size[1])[:, None]
    col = np.zeros((im.size[1], im.size[0], 4), np.uint8)
    for c in range(3): col[..., c] = (WHITE[c] * (1 - g ** 1.4 * 0.95) + LIME[c] * (g ** 1.4 * 0.95)).astype(np.uint8)
    col[..., 3] = np.array(mask)
    im = Image.fromarray(col)
    dd = ImageDraw.Draw(im)
    # glow + shadow
    a = im.split()[3]
    glow = Image.new("RGBA", im.size, (255, 255, 230, 0)); glow.putalpha(a.filter(ImageFilter.GaussianBlur(18)).point(lambda v: v * 0.30))
    shadow = Image.new("RGBA", im.size, (0, 0, 0, 0)); shadow.putalpha(a.filter(ImageFilter.GaussianBlur(14)).point(lambda v: v * 0.55))
    outi = Image.new("RGBA", im.size, (0, 0, 0, 0)); outi.alpha_composite(shadow, (0, 8)); outi.alpha_composite(glow); outi.alpha_composite(im)
    BIG_CACHE[key] = (outi, pad); return BIG_CACHE[key]

def lead_layout(words, size, maxw=900):
    """Wrap lead words into lines (max width 900). Returns list of lines of (word, font, w, italic)."""
    fs = font("InterDisplay-SemiBold.otf", size); fi = serif(size * 1.22)
    items = []
    for w, t in words:
        it = w.startswith("*")
        ww = w.strip("*"); fnt = fi if it else fs
        items.append((ww, t, fnt, text_w(fnt, ww), it))
    sp = int(size * 0.28); lines = [[]]; cur = 0
    for it in items:
        if lines[-1] and cur + sp + it[3] > maxw: lines.append([]); cur = 0
        lines[-1].append(it); cur += (sp if cur else 0) + it[3]
    return lines, sp

def draw_shadow_text(layer, xy, s, fnt, fill, alpha):
    if alpha <= 0.01: return
    tmp = Image.new("RGBA", layer.size, (0, 0, 0, 0)); d = ImageDraw.Draw(tmp)
    d.text(xy, s, font=fnt, fill=fill + (int(255 * alpha),))
    sh = Image.new("RGBA", layer.size, (0, 0, 0, 0)); sh.putalpha(tmp.split()[3].filter(ImageFilter.GaussianBlur(6)).point(lambda v: v * 0.8))
    layer.alpha_composite(sh, (0, 3)); layer.alpha_composite(tmp)

def plus(d, cx, cy, r, col, a, wdt=7):
    c = col + (int(255 * a),)
    d.line([(cx - r, cy), (cx + r, cy)], fill=c, width=wdt); d.line([(cx, cy - r), (cx, cy + r)], fill=c, width=wdt)

# ---------------- caption groups (output times) ----------------
GR = []
for src, lead, main, mt, style in G:
    lw = [(w, src2out(src, t) - 0.08) for w, t in lead]
    m_t = src2out(src, mt) - 0.08 if main else None
    t0 = lw[0][1] if lw else m_t
    GR.append(dict(lead=lw, main=main, mt=m_t, t0=t0 - 0.05, style=style))
for i, g in enumerate(GR):
    g["t1"] = (GR[i + 1]["t0"] - 0.10) if i + 1 < len(GR) else CUT_END - 0.05
    if g["style"] == "q": g["t1"] = min(g["t1"], max(g["t1"] - 0.25, (g["mt"] if g["mt"] is not None else g["t0"]) + 0.55))
    # never cross a layout boundary by more than the dissolve
    s = seg_at(max(g["t0"], 0));

def mode_at(to):
    i = seg_at(to); return segs[i]["mode"] if i is not None else "END"

def caption_layer(to):
    L = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    for g in GR:
        if not (g["t0"] <= to <= g["t1"] + 0.25): continue
        out_a = 1 - smooth((to - g["t1"]) / 0.25)
        mode = mode_at(min(max(g["t0"] + 0.3, 0), CUT_END - 0.01))
        dark = g["style"].startswith("dark") or g["style"] == "q"
        lsize = 62 if dark else 46
        lines, sp = lead_layout(g["lead"], lsize, 740 if dark else 900) if g["lead"] else ([], 0)
        lead_h = len(lines) * int(lsize * 1.32)
        kk = min(max(round(to * FPS), 0), NF - 1)
        wts = PLAN.get(kk, [(1.0, mode, None)])
        w_split = sum(w for w, m, _ in wts if m.startswith("SPLIT"))
        big = big_word_img(g["main"], 112 if dark else (104 if w_split > 0.5 else 116)) if g["main"] else None
        bh = (big[0].size[1] - 2 * big[1]) if big else 0
        tot = lead_h + (bh + 6 if big else 0)
        if dark: cy = 930
        else:
            # follow the CURRENT layout (groups can span a layout change): split -> above the seam, in the
            # girl's chest area (never over Timur's face in the bottom panel); man -> on his chest
            # no sliding across faces: jump to the new layout's spot, hidden while the layouts cross-dissolve
            cy = (945 - tot / 2) if w_split >= 0.5 else 1470
            out_a *= min(1.0, max(0.0, (abs(2 * w_split - 1) - 0.6) / 0.4))
        y = int(cy - tot / 2)
        # lead words: fade + rise per word, dim -> white karaoke
        for line in lines:
            lw = sum(it[3] for it in line) + sp * (len(line) - 1); x = (W - lw) // 2
            for ww, t, fnt, wpx, it in line:
                p = (to - t) / 0.35
                a = smooth(p * 1.4) * out_a
                lit = 0.55 + 0.45 * smooth((to - t) / 0.18)
                dy = int(14 * (1 - ease_out(p)))
                col = LIME if it else tuple(int(255 * lit) for _ in range(3))
                if it: col = tuple(int(c * lit + 255 * 0 * (1 - lit)) for c in LIME)
                yo = y - int(lsize * 0.30) - (int(lsize * 0.12) if it else 0)
                draw_shadow_text(L, (x, yo + dy), ww, fnt, col, a)
                x += wpx + sp
            y += int(lsize * 1.32)
        if big and to >= g["mt"] - 0.02:
            im, pad = big; p = to - g["mt"]
            sc = 1.18 - 0.18 * spring(p / 0.9)
            a = smooth(p / 0.16) * out_a
            bw, bhh = im.size
            iw, ih = max(1, int(bw * sc)), max(1, int(bhh * sc))
            imr = im.resize((iw, ih), Image.BILINEAR) if abs(sc - 1) > 0.003 else im
            if a < 0.999:
                al = imr.split()[3].point(lambda v: int(v * a)); imr = imr.copy(); imr.putalpha(al)
            bx = (W - iw) // 2; by = int(y + 6 + bh / 2 - ih / 2)
            # motion trail while scaling
            if p < 0.25:
                tr = imr.copy(); tr.putalpha(tr.split()[3].point(lambda v: int(v * 0.25 * (1 - p / 0.25))))
                L.alpha_composite(tr.filter(ImageFilter.GaussianBlur(6)), (bx, by - 10))
            L.alpha_composite(imr, (bx, by))
            if g["main"] == "RIEKER":
                ls = int(max(40, (ih - 2 * pad) * 1.05) * (0.7 + 0.3 * spring((p - 0.1) / 0.9)))
                lg = LOGO.resize((ls, ls), Image.LANCZOS)
                if a < 0.999: lg.putalpha(lg.split()[3].point(lambda v: int(v * a)))
                L.alpha_composite(lg, (int(bx + pad - ls - 18), int(by + ih / 2 - ls / 2)))
            if g["style"] == "dark_strike":
                q = ease_out((p - 0.30) / 0.35, 4)
                if q > 0:
                    d0 = ImageDraw.Draw(L); ly = by + ih // 2 + 4
                    x0s = bx + pad - 20; x1s = x0s + (iw - 2 * pad + 40) * q
                    d0.rounded_rectangle([x0s, ly - 9, x1s, ly + 9], radius=9, fill=LIME + (int(255 * out_a),))
            # decor: lime plus + small ring arc beside big word, away from faces
            d = ImageDraw.Draw(L); da = smooth((p - 0.15) / 0.3) * out_a
            if da > 0.01:
                rx = bx + iw - pad + 30; ry = by + pad - 10
                r = 20 * (0.6 + 0.4 * spring((p - 0.15) / 0.8))
                plus(d, min(rx, W - 40), max(ry, 30), r, LIME, da)
                plus(d, max(bx + pad - 40, 30), by + ih - pad + 10, r * 0.55, WHITE, da * 0.8, 5)
                if dark:
                    ang = (to * 60) % 360
                    d.arc([W/2 - 330, by + ih/2 - 210, W/2 + 330, by + ih/2 + 210], ang, ang + 70, fill=WHITE + (int(200 * da),), width=8)
                    d.arc([W/2 - 330, by + ih/2 - 210, W/2 + 330, by + ih/2 + 210], ang + 180, ang + 230, fill=WHITE + (int(200 * da),), width=8)
    return L

# ---------------- dark scene / end card backgrounds ----------------
def spotlight_bg(to, strength=1.0):
    bg = np.zeros((H, W, 3), np.float32) + np.array([10, 10, 12], np.float32)
    cone = np.clip(1 - np.abs(xx - W / 2) / (90 + yy * 0.38), 0, 1) ** 1.6 * np.clip(1 - yy / 1500, 0, 1) ** 0.8
    floor = np.clip(1 - ((xx - W/2) / 420.0) ** 2 - ((yy - 1500) / 120.0) ** 2, 0, 1) ** 1.5
    lamp = np.exp(-(((xx - W/2) / 110.0) ** 2 + ((yy - 60) / 26.0) ** 2))
    v = (cone * 70 + floor * 55 + lamp * 230) * strength
    bg += v[..., None] * np.array([1.0, 1.0, 0.96])
    return np.clip(bg, 0, 255)
SPOT = spotlight_bg(0).astype(np.uint8)
LOGO = Image.open("/home/user/rieker-montaj/projects/m5050/assets/rieker_logo.png").convert("RGBA")

def glass_frame(L, cx, cy, w, h, a, to=0.0, label=None):
    if a <= 0.01: return
    d = ImageDraw.Draw(L)

    d.rounded_rectangle([cx - w/2, cy - h/2, cx + w/2, cy + h/2], radius=80, fill=(255, 255, 255, int(16 * a)), outline=(255, 255, 255, int(70 * a)), width=3)
    d.rounded_rectangle([cx - 60, cy - h/2 + 30, cx + 60, cy - h/2 + 46], radius=8, fill=(255, 255, 255, int(220 * a)))
    # pixel squares row, lighting up one by one
    n = 9; sz = 26; gap = 14; x0 = cx - (n * sz + (n - 1) * gap) / 2; yq = cy + h / 2 - 110
    lit = int((to * 3.2) % (n + 3))
    for i in range(n):
        on = i <= lit
        d.rectangle([x0 + i * (sz + gap), yq, x0 + i * (sz + gap) + sz, yq + sz],
                    fill=(LIME if on else (70, 70, 74)) + (int((235 if on else 160) * a),))
    # slow rotating ring
    ang = (to * 40) % 360
    d.arc([cx - 300, cy - 360, cx + 300, cy + 240], ang, ang + 55, fill=(255, 255, 255, int(110 * a)), width=4)
    d.arc([cx - 300, cy - 360, cx + 300, cy + 240], ang + 180, ang + 215, fill=LIME + (int(160 * a),), width=4)
    plus(d, cx - w / 2 + 70, cy - h / 2 + 90, 16, LIME, a, 5); plus(d, cx + w / 2 - 70, cy + h / 2 - 170, 12, WHITE, a * 0.8, 4)
    if label:   # drawn last: ImageDraw replaces pixels, so anything after would cut it
        fl = font("InterDisplay-Black.otf", 40); bb = fl.getbbox(label); tw = bb[2] - bb[0]; th = bb[3] - bb[1]
        ly = cy - h / 2 - 2
        d.rounded_rectangle([cx - tw / 2 - 36, ly - 36, cx + tw / 2 + 36, ly + 36], radius=36, fill=LIME + (int(255 * a),))
        d.text((cx - tw / 2 - bb[0], ly - th / 2 - bb[1]), label, font=fl, fill=(14, 14, 16, int(255 * a)))

def end_card(to):
    p = to - CUT_END
    img = Image.fromarray(SPOT).convert("RGBA"); d = ImageDraw.Draw(img)
    a1 = smooth(p / 0.4)
    sc = 0.82 + 0.18 * spring(p / 0.9)
    lay = Image.new("RGBA", (W, H), (0, 0, 0, 0)); dl = ImageDraw.Draw(lay)
    ls = int(330 * sc); lg = LOGO.resize((ls, ls), Image.LANCZOS)
    lg.putalpha(lg.split()[3].point(lambda v: int(v * a1)))
    glow = Image.new("RGBA", (ls + 120, ls + 120), (0, 0, 0, 0)); ImageDraw.Draw(glow).ellipse([60, 60, ls + 60, ls + 60], fill=(255, 255, 255, int(70 * a1)))
    lay.alpha_composite(glow.filter(ImageFilter.GaussianBlur(30)), (W // 2 - ls // 2 - 60, 600 - ls // 2 - 60))
    lay.alpha_composite(lg, (W // 2 - ls // 2, 600 - ls // 2))
    fc_ = serif(66); s1_ = "продолжение следует"
    dl.text(((W - text_w(fc_, s1_)) / 2, 815), s1_, font=fc_, fill=LIME + (int(255 * smooth((p - 0.25) / 0.4)),))
    fs = font("InterDisplay-SemiBold.otf", 42); s2 = "подпишитесь, чтобы не пропустить"
    dl.text(((W - text_w(fs, s2)) / 2, 915), s2, font=fs, fill=(225, 225, 225, int(255 * smooth((p - 0.4) / 0.4))))
    # subscribe button
    pb = (p - 0.65); ab = smooth(pb / 0.3)
    bs = 0.8 + 0.2 * spring(pb / 0.9)
    press = 1 - 0.07 * math.exp(-((p - 1.75) / 0.08) ** 2)
    bw, bh = int(640 * bs * press), int(150 * bs * press); cx, cy = W // 2, 1140
    clicked = p > 1.75
    fill = (255, 255, 255) if clicked else LIME
    dl.rounded_rectangle([cx - bw/2, cy - bh/2, cx + bw/2, cy + bh/2], radius=bh // 2, fill=fill + (int(255 * ab),))
    fb = font("InterDisplay-Black.otf", 56 * bs * press); s3 = "ПОДПИСАНО ✓" if clicked else "ПОДПИСАТЬСЯ"
    if clicked: s3 = "ВЫ ПОДПИСАНЫ"
    dl.text((cx - text_w(fb, s3) / 2, cy - bh * 0.30), s3, font=fb, fill=(14, 14, 16, int(255 * ab)))
    # cursor
    pc = smooth((p - 1.1) / 0.6)
    if p > 1.1:
        kx = cx + 380 - 300 * pc; ky = cy + 260 - 230 * pc
        pts = [(kx, ky), (kx, ky + 70), (kx + 18, ky + 54), (kx + 32, ky + 84), (kx + 44, ky + 78), (kx + 30, ky + 50), (kx + 54, ky + 50)]
        dl.polygon(pts, fill=(255, 255, 255, 255), outline=(10, 10, 10, 255))
    if clicked:
        q = (p - 1.75) / 0.5
        if q < 1:
            r = 90 + 160 * ease_out(q); dl.ellipse([cx - r * 2.2, cy - r, cx + r * 2.2, cy + r], outline=LIME + (int(200 * (1 - q)),), width=6)
    for (px, py, rr) in [(200, 380, 24), (880, 430, 16), (170, 1330, 14), (900, 1360, 22)]:
        plus(dl, px, py + 8 * math.sin(p * 3 + px), rr, LIME if px % 2 == 0 else WHITE, smooth((p - 0.3) / 0.5))
    img.alpha_composite(lay)
    return np.array(img.convert("RGB"))

# ---------------- b-roll (full-screen cutaways over Timur's voice, slow Ken Burns) ----------------
BR = []
for n_, (name, a, b) in enumerate(BROLL):
    o0, o1 = src2out("tim", a), src2out("tim", b)
    j = seg_at(o0 + 0.01)
    while j + 1 < len(segs) and segs[j + 1]["mode"] == segs[j]["mode"]: j += 1
    o1 = min(o1, segs[j]["o"] + segs[j]["n"] / FPS - XF / FPS - 0.04)
    im = cv2.cvtColor(cv2.imread(f"broll/{name}.jpg"), cv2.COLOR_BGR2RGB)
    s0 = max(W / im.shape[1], H / im.shape[0]) * 1.16
    im = grade(cv2.resize(im, (int(im.shape[1] * s0), int(im.shape[0] * s0)), interpolation=cv2.INTER_AREA))
    BR.append(dict(img=im, o0=o0, o1=o1, dir=1 if n_ % 2 == 0 else -1))
    print("broll", name, round(o0, 2), round(o1, 2), file=sys.stderr)
def broll(to):
    for b in BR:
        if b["o0"] <= to <= b["o1"]:
            p = (to - b["o0"]) / (b["o1"] - b["o0"])
            a = smooth((to - b["o0"]) / 0.32) * smooth((b["o1"] - to) / 0.32)
            im = b["img"]; ih, iw = im.shape[:2]
            sc = (1.0 + 0.10 * p) if b["dir"] > 0 else (1.10 - 0.10 * p)    # slow push-in / pull-out
            hh = min(ih, iw * H / W) / sc; ww = hh * W / H
            cx = iw / 2 + b["dir"] * 60 * (p - 0.5); cy = ih / 2
            x0 = min(max(cx - ww / 2, 0), iw - ww); y0 = min(max(cy - hh / 2, 0), ih - hh)
            M = np.float32([[W / ww, 0, -x0 * W / ww], [0, H / hh, -y0 * H / hh]])
            return cv2.warpAffine(im, M, (W, H), flags=cv2.INTER_AREA).astype(np.float32), a
    return None, 0.0

# ---------------- pass 2 ----------------
def base_frame(k):
    acc = np.zeros((H, W, 3), np.float32)
    for w, m, f in PLAN[k]:
        if m == "END": return end_card(k / FPS).astype(np.float32)
        if m in ("DARK", "DARK_Q"): fr_ = SPOT.astype(np.float32)
        else: fr_ = mm[slots[(f, m)]].astype(np.float32)
        acc += w * fr_
    return acc

rng = np.random.default_rng(5)
CAPLOG = {} if os.environ.get("CAPLOG") else None
def finish(img_f):
    img_f *= VIG
    n = rng.standard_normal((H // 2, W // 2)).astype(np.float32)
    n = cv2.resize(n, (W, H), interpolation=cv2.INTER_LINEAR) * 2.0
    img_f += n[..., None]
    return np.clip(img_f, 0, 255).astype(np.uint8)

ow, oh = int(W * SCALE) // 2 * 2, int(H * SCALE) // 2 * 2
enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{ow}x{oh}", "-r", str(FPS), "-i", "-",
                        "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p", "-profile:v", "high", "-level:v", "4.2",
                        "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-movflags", "+faststart", OUT], stdin=subprocess.PIPE)
for k in frames:
    to = k / FPS
    img = base_frame(k)
    if to < CUT_END:
        # split divider line
        ws = [w for w, m, _ in PLAN[k] if m.startswith("SPLIT")]
        L = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        if ws:
            d = ImageDraw.Draw(L); a = sum(ws)
            d.rectangle([0, 957, W, 963], fill=LIME + (int(230 * a),))
        wd = sum(w for w, m, _ in PLAN[k] if m in ("DARK", "DARK_Q"))
        if wd > 0:
            isq = any(m == "DARK_Q" for _, m, _ in PLAN[k])
            glass_frame(L, W / 2, 930, 860, 1080, wd, to, "ВОПРОС" if isq else None)
        # light bottom gradient only in MAN mode (caption readability)
        bfr, ba = broll(to)
        if ba > 0: img = img * (1 - ba) + bfr * ba
        wm = sum(w for w, m, _ in PLAN[k] if m == "MAN")
        if wm > 0:
            g = np.clip((np.arange(H) - 1150) / 770, 0, 1) ** 1.5 * 0.50 * wm
            img *= (1 - g)[:, None, None]
        cap = caption_layer(to)
        if CAPLOG is not None: CAPLOG[k] = cap.getbbox()
        L.alpha_composite(cap)
        la = np.asarray(L).astype(np.float32); al = la[..., 3:4] / 255
        img = img * (1 - al) + la[..., :3] * al
    out = finish(img)
    if SCALE != 1: out = cv2.resize(out, (ow, oh), interpolation=cv2.INTER_AREA)
    enc.stdin.write(out.tobytes())
enc.stdin.close(); enc.wait()
if CAPLOG is not None: json.dump({str(k): v for k, v in CAPLOG.items()}, open("cache/caplog.json", "w"))
json.dump(dict(total=TOTAL, cut_end=CUT_END, segs=[(s["src"], s["a"], s["b"], s["o"]) for s in segs]), open("plan/timeline.json", "w"))
print("done", OUT, TOTAL, file=sys.stderr)
