# Rieker New Year sale — Alif "Barakali Juma" style renderer.
# usage: python3 scripts/render.py OUT.mp4 [t0 t1]   (t in output seconds; stills: --still t1,t2,...)
import sys, json, math, subprocess, numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont, ImageFilter
sys.path.insert(0, 'scripts'); from plan import SEGS, END, FPS, offsets
W, H = 1080, 1920
OFFS, TV = offsets(); TT = TV + END
FD = '/usr/share/fonts/opentype/inter/'
F_LEAD = FD + 'InterDisplay-BoldItalic.otf'; F_MAIN = FD + 'InterDisplay-BlackItalic.otf'
WORDS = json.load(open('work/words.json'))
WSHIFT = -0.08
LEAD_Y = 232; LEAD_S = 46; LEAD_LH = 58; MAX_W = 960

def wt(i): return WORDS[i][0]
def find(word, after=0.0):
    for k, w in enumerate(WORDS):
        if w[0] >= after - 0.05 and w[2].lower().strip('.,?!').startswith(word.lower()): return k
    raise KeyError(word)

# caption groups: lead (small white), main lines (big red), main word, start search time
def G(lead, first, main, mainword, after):
    k0 = find(first, after); km = find(mainword, WORDS[k0][0])
    return dict(lead=lead, k0=k0, main=main, tm=WORDS[km][0], logo=None)
GROUPS = [
    G('Скидки до', 'Скидки', ['−50%'], 'минус', 0),
    G('до', 'до', ['−70%'], 'минус', 1.5),
    G('и даже до', 'и', ['−80%'], 'минус', 2.6),
    G('во всех филиалах', 'во', ['RIEKER'], 'Рикер', 5.0),
    G('Новый год — это время', 'Вот', ['ЧУДЕС'], 'чудес', 6.7),
    G('и, кажется, одно из них', 'и', ['УЖЕ ПРОИЗОШЛО'], 'уже', 8.1),
    G('потому что любимая обувь стала ещё', 'потому', ['ДОСТУПНЕЙ'], 'доступ', 10.2),
    G('Самое время', 'Самое', ['ПОРАДОВАТЬ СЕБЯ'], 'порадов', 13.0),
    G('и выбрать', 'и', ['ПОДАРОЧКИ', 'ДЛЯ БЛИЗКИХ'], 'подароч', 14.6),
    G('Выбирайте', 'Выбирайте', ['ЛЮБИМЫЕ МОДЕЛИ'], 'любимые', 16.7),
    G('присматривайте', 'присматр', ['ПОДАРКИ'], 'подарки', 18.2),
    G('и обязательно воспользуйтесь', 'и', ['ВОЗМОЖНОСТЬЮ'], 'возможн', 19.4),
    G('купить качественную и', 'купить', ['КОМФОРТНУЮ ОБУВЬ'], 'комфорт', 22.1),
    G('по', 'по', ['ДОСТУПНОЙ ЦЕНЕ'], 'доступной', 24.8),
    G('А с такими', 'А', ['СКИДКАМИ'], 'скидками', 25.8),
    G('самое время не откладывать', 'самое', ['ПОКУПКУ НА ПОТОМ'], 'покупку', 27.1),
    G('И ещё раз напомню, что', 'И', ['НОВОГОДНИЕ', 'РАСПРОДАЖИ'], 'новогод', 30.1),
    G('действуют во всех филиалах', 'действуют', ['RIEKER'], 'Рикер', 32.7),
    G('С', 'С', ['НАСТУПАЮЩИМ!'], 'наступ', 34.8),
]
for g, n in zip(GROUPS, GROUPS[1:] + [None]):
    g['end'] = (WORDS[n['k0']][0] + WSHIFT - 0.02) if n else TV - 0.04
# logos: (kind, t_in, t_out)
LOGOS = [('rieker', GROUPS[3]['tm'] - 0.1, GROUPS[3]['end']), ('rieker', GROUPS[17]['tm'] - 0.1, GROUPS[17]['end'])]

# ---------------------------------------------------------------- easing
def clamp(x): return max(0.0, min(1.0, x))
def eo3(x): x = clamp(x); return 1 - (1 - x) ** 3
def eio(x): x = clamp(x); return x * x * x * (x * (6 * x - 15) + 10)
def spring(x, z=0.55, f=2.2):
    x = max(0.0, x)
    if x >= 1.6: return 1.0
    w = 2 * math.pi * f
    return 1 - math.exp(-z * w * x) * math.cos(w * math.sqrt(1 - z * z) * x)

# ---------------------------------------------------------------- sprites
def text_size(font, s):
    b = font.getbbox(s); return b[2] - b[0], b
def lead_sprite(word):
    f = ImageFont.truetype(F_LEAD, LEAD_S); w, b = text_size(f, word); pad = 24
    im = Image.new('L', (w + 2 * pad, LEAD_S + 2 * pad + 12), 0)
    ImageDraw.Draw(im).text((pad - b[0], pad), word, font=f, fill=255)
    m = np.array(im).astype(np.float32) / 255
    sh = np.array(im.filter(ImageFilter.GaussianBlur(7))).astype(np.float32) / 255
    sh = np.roll(sh, 3, 0)
    rgba = np.zeros(m.shape + (4,), np.float32)
    a = np.clip(m + sh * 0.55 * (1 - m), 0, 1)
    col = m[..., None] * np.array([255, 255, 255]) + (1 - m[..., None]) * np.array([20, 10, 10])
    rgba[..., :3] = col; rgba[..., 3] = a
    return rgba, w, pad
def main_sprite(lines, size):
    f = ImageFont.truetype(F_MAIN, size); lh = int(size * 1.0); pad = 40
    ws = [text_size(f, s)[0] for s in lines]; Wd = max(ws) + 2 * pad; Hd = lh * len(lines) + 2 * pad + int(size * 0.25)
    im = Image.new('L', (Wd, Hd), 0); d = ImageDraw.Draw(im)
    for i, s in enumerate(lines):
        w, b = text_size(f, s); d.text(((Wd - w) // 2 - b[0], pad + i * lh - int(size * 0.08)), s, font=f, fill=255)
    m = np.array(im).astype(np.float32) / 255
    glow = np.array(im.filter(ImageFilter.GaussianBlur(9))).astype(np.float32) / 255
    sh = np.roll(np.array(im.filter(ImageFilter.GaussianBlur(10))).astype(np.float32) / 255, 8, 0)
    y = np.linspace(0, 1, Hd)[:, None]
    top = np.array([236, 46, 56]); bot = np.array([176, 16, 28])
    grad = top * (1 - y[..., None]) + bot * y[..., None]
    grad = np.broadcast_to(grad, (Hd, Wd, 3))
    a_glow = np.clip(glow * 1.6, 0, 1) * 0.55
    a_sh = sh * 0.35
    # composite: shadow (dark) under white glow under red fill
    rgb = np.zeros((Hd, Wd, 3), np.float32); a = np.zeros((Hd, Wd), np.float32)
    for col, al in ((np.array([30, 0, 0]), a_sh), (np.array([255, 255, 255]), a_glow), (None, m)):
        c = grad if col is None else np.broadcast_to(col, (Hd, Wd, 3))
        rgb = c * al[..., None] + rgb * (1 - al[..., None]); a = al + a * (1 - al)
    out = np.zeros((Hd, Wd, 4), np.float32)
    out[..., :3] = np.where(a[..., None] > 1e-4, rgb / np.maximum(a[..., None], 1e-4) * 1, 0)
    out[..., :3] = np.clip(rgb / np.maximum(a[..., None], 1e-4), 0, 255); out[..., 3] = a
    return out, lh

def fit_size(lines, maxs=118, mins=72):
    for s in range(maxs, mins - 1, -2):
        f = ImageFont.truetype(F_MAIN, s)
        if max(text_size(f, l)[0] for l in lines) <= 980: return s
    return mins

def layout_group(g):
    f = ImageFont.truetype(F_LEAD, LEAD_S); sp = f.getlength(' ')
    words = g['lead'].split(); items = []; lines = [[]]; lw = [0]
    for i, w in enumerate(words):
        spr, ww, pad = lead_sprite(w)
        if lines[-1] and lw[-1] + sp + ww > MAX_W: lines.append([]); lw.append(0)
        if lines[-1]: lw[-1] += sp
        lines[-1].append((i, spr, ww, pad, lw[-1])); lw[-1] += ww
    for li, (L, tw) in enumerate(zip(lines, lw)):
        x0 = (W - tw) / 2
        for i, spr, ww, pad, xo in L:
            k = g['k0'] + i; t = WORDS[k][0] + WSHIFT if k < len(WORDS) else g['tm']
            if g is GROUPS[0]: t = min(t, 0.0) if i == 0 else t
            items.append(dict(spr=spr, x=x0 + xo - pad, y=LEAD_Y + li * LEAD_LH - pad, t=t))
    g['lead_items'] = items
    size = fit_size(g['main']); spr, lh = main_sprite(g['main'], size)
    g['main_spr'] = spr; g['main_y'] = LEAD_Y + len(lines) * LEAD_LH + 2
    g['size'] = size
for g in GROUPS: layout_group(g)
for it, t in zip(GROUPS[4]['lead_items'], (0, 0.08, 0.16, 0.26, 0.44)): it['t'] = WORDS[GROUPS[4]['k0']][0] + WSHIFT + t   # 'Новый год' heard as one word
GROUPS[0]['lead_items'][0]['t'] = -1.0; GROUPS[0]['lead_items'][1]['t'] = -1.0   # hook visible on frame 1

def load_logo(p, width, rot=0.0):
    im = Image.open(p).convert('RGBA'); h = int(im.height * width / im.width)
    im = im.resize((width, h), Image.LANCZOS)
    pad = 40; can = Image.new('RGBA', (width + 2 * pad, h + 2 * pad), (0, 0, 0, 0))
    sh = Image.new('L', can.size, 0); sh.paste(im.split()[3], (pad, pad + 8)); sh = sh.filter(ImageFilter.GaussianBlur(12))
    shadow = Image.new('RGBA', can.size, (0, 0, 0, 0)); shadow.putalpha(sh.point(lambda v: int(v * 0.45)))
    can.alpha_composite(shadow); can.alpha_composite(im, (pad, pad))
    if rot: can = can.rotate(rot, Image.BICUBIC, expand=True)
    a = np.array(can).astype(np.float32); a[..., 3] /= 255; return a
LOGO_SPR = {'rieker': load_logo('assets/rieker_circle.png', 190)}
LOGO_POS = {'rieker': (950, 1585)}

# ---------------------------------------------------------------- compositing
def blit(dst, spr, cx, cy, scale=1.0, alpha=1.0, xoff=0.0):
    """spr: float RGBA (0-255 rgb, 0-1 a). cx,cy = centre."""
    if alpha <= 0.003 or scale <= 0.01: return
    if abs(scale - 1) > 1e-3:
        h, w = spr.shape[:2]; nw, nh = max(2, int(w * scale)), max(2, int(h * scale))
        pre = spr.copy(); pre[..., :3] *= pre[..., 3:4]
        pre = cv2.resize(pre, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        rgb = pre[..., :3] / np.maximum(pre[..., 3:4], 1e-4); spr = np.dstack([rgb, pre[..., 3]])
    h, w = spr.shape[:2]; x0 = int(round(cx - w / 2 + xoff)); y0 = int(round(cy - h / 2))
    xa, ya, xb, yb = max(0, x0), max(0, y0), min(W, x0 + w), min(H, y0 + h)
    if xa >= xb or ya >= yb: return
    s = spr[ya - y0:yb - y0, xa - x0:xb - x0]; a = s[..., 3:4] * alpha
    d = dst[ya:yb, xa:xb]; d[:] = s[..., :3] * a + d * (1 - a)

def draw_overlays(fr, t):
    for g in GROUPS:
        t0 = g['lead_items'][0]['t']; te = g['end']
        if t < t0 - 0.05 or t > te + 0.02: continue
        ex = 1 - eio((t - (te - 0.20)) / 0.20)  # exit fade
        for it in g['lead_items']:
            p = (t - it['t']) / 0.30
            if p <= 0: continue
            a = eo3(p) * ex; dy = (1 - eo3(p)) * 10
            h, w = it['spr'].shape[:2]
            blit(fr, it['spr'], it['x'] + w / 2, it['y'] + h / 2 + dy, 1.0, a)
        tm = g['tm'] - 0.06
        if t >= tm:
            p = (t - tm) / 0.34; e = eo3(p)
            sc = 1.22 - 0.22 * e; a = clamp((t - tm) / 0.16) * ex
            spr = g['main_spr']; h, w = spr.shape[:2]; cy = g['main_y'] + h / 2 - 40
            if p < 1:   # soft trail to the right
                for k, (dx, ga) in enumerate(((60, 0.22), (120, 0.12), (190, 0.06))):
                    blit(fr, spr, W / 2, cy, sc, a * ga * (1 - e), xoff=dx * (1 - e))
            blit(fr, spr, W / 2, cy, sc * (1 + 0.03 * (1 - ex)), a)
    for kind, ti, to in LOGOS:
        if t < ti or t > to + 0.3: continue
        p = (t - ti) / 0.55; sc = spring(p * 1.1) if p < 1.45 else 1.0
        ex = 1 - eio((t - to) / 0.25)
        a = clamp((t - ti) / 0.12) * ex; sc *= (0.9 + 0.1 * ex)
        cx, cy = LOGO_POS[kind]
        blit(fr, LOGO_SPR[kind], cx, cy + (1 - clamp(p)) * 20, max(0.02, sc), a)

# ---------------------------------------------------------------- footage
DEC_W, DEC_H = 1188, 2112
GRADE = ("colorchannelmixer=rr=0.94:gg=0.985:bb=1.055,eq=gamma=1.16:brightness=0.025:contrast=1.03:saturation=1.10,"
         "curves=all='0/0.01 0.25/0.29 0.5/0.57 0.75/0.82 1/0.99',colorbalance=rm=-0.015:bm=0.01:rh=-0.01:bh=0.01")
HANDLE = 2
class Reader:
    def __init__(self, i):
        c, a, b = SEGS[i]; self.a = a; self.start = a - HANDLE / FPS; self.n = int(round((b - a) * FPS)) + 2 * HANDLE
        ss = max(0.0, self.start); self.lead = int(round((ss - self.start) * FPS))
        self.p = subprocess.Popen(['ffmpeg', '-v', 'error', '-ss', f'{ss:.3f}', '-i', f'src/{c}.mp4', '-frames:v', str(self.n),
                                   '-vf', f'scale={DEC_W}:{DEC_H}:flags=lanczos,unsharp=5:5:0.55:5:5:0,{GRADE},format=rgb24',
                                   '-f', 'rawvideo', '-'], stdout=subprocess.PIPE)
        self.buf = {}; self.k = 0; self.last = None
    def get(self, j):   # j = frame index relative to start (incl. handle)
        j = max(j, self.lead)
        while self.k <= j:
            raw = self.p.stdout.read(DEC_W * DEC_H * 3)
            if len(raw) < DEC_W * DEC_H * 3: break
            self.buf[self.k + self.lead] = np.frombuffer(raw, np.uint8).reshape(DEC_H, DEC_W, 3); self.k += 1
            for q in [q for q in self.buf if q < self.k + self.lead - 6]: del self.buf[q]
        if j in self.buf: return self.buf[j]
        return self.buf[max(self.buf)]
    def close(self):
        try: self.p.kill()
        except Exception: pass

def zoom_frame(img, t):
    z = 1.035 + 0.03 * (0.5 - 0.5 * math.cos(2 * math.pi * t / 18))
    s = W * z / DEC_W; ax, ay = 0.5, 0.42
    M = np.float32([[s, 0, W * ax - DEC_W * ax * s], [0, s, H * ay - DEC_H * ay * s]])
    return cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REFLECT)

yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
VIG = (1 - 0.10 * np.clip(((xx - W / 2) / (W * 0.75)) ** 2 + ((yy - H * 0.45) / (H * 0.70)) ** 2, 0, 1.4))[..., None]
rng = np.random.default_rng(3)
GRAIN = [rng.normal(0, 3.2, (H // 2, W // 2)).astype(np.float32) for _ in range(6)]
def finish(fr, k):
    fr *= VIG
    g = cv2.resize(GRAIN[k % 6], (W, H), interpolation=cv2.INTER_LINEAR)[..., None]
    fr += g
    return fr

readers = {}
def seg_frame(i, j):  # j = index within segment (0 = first frame at src_in)
    if i not in readers: readers[i] = Reader(i)
    return readers[i].get(j + HANDLE)
def footage(k):
    t = k / FPS
    i = max(q for q in range(len(SEGS)) if OFFS[q] <= t + 1e-6)
    j = k - int(round(OFFS[i] * FPS))
    A = seg_frame(i, j).astype(np.float32)
    # dissolve around boundaries (4 frames, handle frames)
    nb = int(round((OFFS[i + 1] if i + 1 < len(SEGS) else TV) * FPS)); pb = int(round(OFFS[i] * FPS))
    if i + 1 < len(SEGS) and k >= nb - 2:
        B = seg_frame(i + 1, k - nb).astype(np.float32); w = eio((k - (nb - 2) + 0.5) / 4); A = A * (1 - w) + B * w
    elif i > 0 and k < pb + 2:
        Bp = seg_frame(i - 1, k - int(round(OFFS[i - 1] * FPS))).astype(np.float32); w = eio((k - (pb - 2) + 0.5) / 4)
        A = Bp * (1 - w) + A * w
    for q in [q for q in readers if q < i - 1]: readers.pop(q).close()
    return zoom_frame(A, t)

# ---------------------------------------------------------------- end card
END_BG = None
def end_bg():
    global END_BG
    if END_BG is None:
        last = footage(int(round(TV * FPS)) - 1)
        b = cv2.GaussianBlur(last, (0, 0), 38)
        END_BG = b * 0.42 + np.array([238, 234, 230], np.float32) * 0.58
    return END_BG
END_R = load_logo('assets/rieker_circle.png', 300)
END_T, _ = main_sprite(['НОВОГОДНЯЯ', 'РАСПРОДАЖА'], 104)
def sub_sprite(s, size=50):
    f = ImageFont.truetype(F_LEAD, size); w, b = text_size(f, s); pad = 30
    im = Image.new('L', (w + 2 * pad, size + 2 * pad + 14), 0); ImageDraw.Draw(im).text((pad - b[0], pad), s, font=f, fill=255)
    m = np.array(im).astype(np.float32) / 255; gl = np.array(im.filter(ImageFilter.GaussianBlur(8))).astype(np.float32) / 255
    o = np.zeros(m.shape + (4,), np.float32); a_g = np.clip(gl * 1.5, 0, 1) * 0.7
    rgb = np.array([255, 255, 255]) * a_g[..., None]; a = a_g
    rgb = np.array([200, 24, 36]) * m[..., None] + rgb * (1 - m[..., None]); a = m + a * (1 - m)
    o[..., :3] = rgb / np.maximum(a[..., None], 1e-4); o[..., 3] = a; return o
END_S = sub_sprite('скидки до −80%', 56)
END_S2 = sub_sprite('во всех филиалах Rieker', 46)
def flake(r):
    n = int(r * 6) | 1; im = Image.new('L', (n, n), 0); ImageDraw.Draw(im).ellipse((n / 2 - r, n / 2 - r, n / 2 + r, n / 2 + r), fill=255)
    m = np.array(im.filter(ImageFilter.GaussianBlur(r * 0.6))).astype(np.float32) / 255
    o = np.zeros((n, n, 4), np.float32); o[..., :3] = 255; o[..., 3] = m; return o
srng = np.random.default_rng(11)
SNOW = [dict(x=srng.uniform(0, W), y=srng.uniform(-200, H), r=srng.uniform(3, 9), v=srng.uniform(60, 150), ph=srng.uniform(0, 6)) for _ in range(70)]
FLK = {}
def snow(fr, u, alpha):
    for f in SNOW:
        r = round(f['r']); FLK.setdefault(r, flake(r))
        y = (f['y'] + f['v'] * u) % (H + 200) - 100; x = f['x'] + 22 * math.sin(u * 1.3 + f['ph'])
        blit(fr, FLK[r], x, y, 1.0, alpha * (0.35 + 0.05 * r))
def end_card(t):
    u = t - TV
    fr = end_bg().copy()
    snow(fr, u, clamp(u / 0.6))
    for spr, cy, d in ((END_R, 640, 0.30), (END_T, 1000, 0.48), (END_S, 1190, 0.66), (END_S2, 1275, 0.78)):
        p = (u - d) / 0.6
        if p <= 0: continue
        sc = spring(p * 1.1) if spr is not END_T else 1.18 - 0.18 * eo3(p * 1.6)
        blit(fr, spr, W / 2, cy + (1 - eo3(p)) * 26, max(0.02, sc), clamp(p * 4))
    return fr

# ---------------------------------------------------------------- main
def frame(k):
    t = k / FPS
    if t < TV - 1e-6:
        fr = footage(k)
        draw_overlays(fr, t)
    else:
        fr = end_card(t)
        # 0.32 s blur dissolve from footage into card
        u = t - TV
        if u < 0.32:
            last = footage(int(round(TV * FPS)) - 1); w = eio(u / 0.32)
            fr = cv2.GaussianBlur(last, (0, 0), 1 + 30 * w) * (1 - w) + fr * w
    return np.clip(finish(fr, k), 0, 255).astype(np.uint8)

if __name__ == '__main__':
    if sys.argv[1] == '--still':
        ts = [float(x) for x in sys.argv[2].split(',')]
        for t in ts:
            k = int(round(t * FPS)); readers.clear()
            Image.fromarray(frame(k)).save(f'qc/still_{t:05.2f}.jpg', quality=92)
            for r in list(readers.values()): r.close()
            readers.clear(); END_BG = None
        sys.exit()
    out = sys.argv[1]; t0 = float(sys.argv[2]) if len(sys.argv) > 2 else 0; t1 = float(sys.argv[3]) if len(sys.argv) > 3 else TT
    k0, k1 = int(round(t0 * FPS)), int(round(t1 * FPS))
    enc = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS),
                            '-i', '-', '-c:v', 'libx264', '-preset', 'medium', '-crf', '14', '-r', str(FPS), '-pix_fmt', 'yuv420p', out], stdin=subprocess.PIPE)
    for k in range(k0, k1):
        enc.stdin.write(frame(k).tobytes())
        if k % 50 == 0: print('frame', k, '/', k1, flush=True)
    enc.stdin.close(); enc.wait(); print('done', out)
