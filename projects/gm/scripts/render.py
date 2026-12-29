# Rieker New Year staff meeting — "champagne gold" montage renderer
# usage: python3 scripts/render.py OUT.mp4 [t0 t1] | --still t1,t2
import sys, json, math, subprocess, numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont, ImageFilter
sys.path.insert(0, 'scripts'); from plan import V, OFFS, TV, END, FPS
W, H = 1080, 1920; TT = TV + END
FD = '/usr/share/fonts/opentype/inter/'
F_LEAD = FD + 'InterDisplay-SemiBoldItalic.otf'; F_MAIN = FD + 'InterDisplay-ExtraBoldItalic.otf'; F_LAB = FD + 'InterDisplay-MediumItalic.otf'
WORDS = [w for w in json.load(open('work/words.json')) if not (w[2] == 'и' and w[0] < 6)]
FIX = {'Все': 'Всех', 'Годом.': 'годом', 'ее': 'её', 'добьетесь': 'добьётесь', 'рад.': 'рад',
       'результатов.': 'результатов', 'хорошем': 'хорошем', 'локации,': 'локации', 'команда,': 'команда', 'ресурс.': 'ресурс', 'Людей': 'Людей', 'грамотами,': 'грамотами,'}
WSHIFT = -0.08
GOLD_T = np.array([255, 236, 180]); GOLD_B = np.array([214, 160, 70])

def clamp(x): return max(0.0, min(1.0, x))
def eo3(x): x = clamp(x); return 1 - (1 - x) ** 3
def eio(x): x = clamp(x); return x * x * x * (x * (6 * x - 15) + 10)
def spring(x, z=0.55, f=2.0):
    x = max(0.0, x)
    if x >= 1.8: return 1.0
    w = 2 * math.pi * f; return 1 - math.exp(-z * w * x) * math.cos(w * math.sqrt(1 - z * z) * x)

def text_size(font, s): b = font.getbbox(s); return b[2] - b[0], b
def white_sprite(s, size, font=F_LEAD, shadow=0.6):
    f = ImageFont.truetype(font, size); w, b = text_size(f, s); pad = 26
    im = Image.new('L', (w + 2 * pad, size + 2 * pad + 14), 0); ImageDraw.Draw(im).text((pad - b[0], pad), s, font=f, fill=255)
    m = np.array(im).astype(np.float32) / 255
    sh = np.roll(np.array(im.filter(ImageFilter.GaussianBlur(7))).astype(np.float32) / 255, 3, 0)
    o = np.zeros(m.shape + (4,), np.float32); a = np.clip(m + sh * shadow * (1 - m), 0, 1)
    o[..., :3] = m[..., None] * 255 + (1 - m[..., None]) * np.array([25, 15, 5]); o[..., 3] = a; return o, w, pad
def gold_sprite(lines, size):
    f = ImageFont.truetype(F_MAIN, size); lh = int(size * 1.02); pad = 40
    ws = [text_size(f, s)[0] for s in lines]; Wd = max(ws) + 2 * pad; Hd = lh * len(lines) + 2 * pad + int(size * 0.25)
    im = Image.new('L', (Wd, Hd), 0); d = ImageDraw.Draw(im)
    for i, s in enumerate(lines):
        w, b = text_size(f, s); d.text(((Wd - w) // 2 - b[0], pad + i * lh - int(size * 0.08)), s, font=f, fill=255)
    m = np.array(im).astype(np.float32) / 255
    glow = np.array(im.filter(ImageFilter.GaussianBlur(14))).astype(np.float32) / 255
    sh = np.roll(np.array(im.filter(ImageFilter.GaussianBlur(9))).astype(np.float32) / 255, 6, 0)
    y = np.linspace(0, 1, Hd)[:, None, None]
    # per-line vertical gradient (light top -> deep gold bottom)
    yl = ((np.arange(Hd) - pad) % lh) / lh; yl = np.clip(yl, 0, 1)[:, None, None]
    grad = np.broadcast_to(GOLD_T * (1 - yl) + GOLD_B * yl, (Hd, Wd, 3))
    rgb = np.zeros((Hd, Wd, 3), np.float32); a = np.zeros((Hd, Wd), np.float32)
    for c, al in ((np.array([40, 20, 0]), sh * 0.55), (np.array([255, 214, 140]), np.clip(glow * 1.4, 0, 1) * 0.35), (None, m)):
        cc = grad if c is None else np.broadcast_to(c, (Hd, Wd, 3))
        rgb = cc * al[..., None] + rgb * (1 - al[..., None]); a = al + a * (1 - al)
    o = np.zeros((Hd, Wd, 4), np.float32); o[..., :3] = np.clip(rgb / np.maximum(a[..., None], 1e-4), 0, 255); o[..., 3] = a
    return o
def fit_size(lines, maxs=112, mins=72):
    for s in range(maxs, mins - 1, -2):
        f = ImageFont.truetype(F_MAIN, s)
        if max(text_size(f, l)[0] for l in lines) <= 960: return s
    return mins

def blit(dst, spr, cx, cy, scale=1.0, alpha=1.0, xoff=0.0):
    if alpha <= 0.003 or scale <= 0.01: return
    if abs(scale - 1) > 1e-3:
        h, w = spr.shape[:2]; nw, nh = max(2, int(w * scale)), max(2, int(h * scale))
        pre = spr.copy(); pre[..., :3] *= pre[..., 3:4]
        pre = cv2.resize(pre, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        spr = np.dstack([pre[..., :3] / np.maximum(pre[..., 3:4], 1e-4), pre[..., 3]])
    h, w = spr.shape[:2]; x0 = int(round(cx - w / 2 + xoff)); y0 = int(round(cy - h / 2))
    xa, ya, xb, yb = max(0, x0), max(0, y0), min(W, x0 + w), min(H, y0 + h)
    if xa >= xb or ya >= yb: return
    s = spr[ya - y0:yb - y0, xa - x0:xb - x0]; a = s[..., 3:4] * alpha
    d = dst[ya:yb, xa:xb]; d[:] = s[..., :3] * a + d * (1 - a)

# ---------------------------------------------------------------- captions
# each group: lead words (small white, karaoke) + gold main lines; pos 'top' / 'bot'
def off(c, a=None):
    for i, v in enumerate(V):
        if v['c'] == 'IMG_' + c and (a is None or abs(v['a'] - a) < 0.05): return OFFS[i]
    raise KeyError(c)
from plan import VOICE
VO = {(c, round(a, 2)): o for c, a, b, o in VOICE}
def words_between(t0, t1): return [w for w in WORDS if t0 - 0.02 <= w[0] < t1]
CAPS = []
def CAP(lead, main, t_lead, t_main, t_end, pos, times=None):
    CAPS.append(dict(lead=lead.split(), main=main, tl=t_lead, tm=t_main, te=t_end, pos=pos, times=times))
def wt(word, after):
    for w in WORDS:
        tok = FIX.get(w[2], w[2]).lower().strip(',.!'); q = word.lower().strip(',.!')
        if w[0] >= after - 0.05 and (tok == q or (len(q) > 3 and tok.startswith(q))): return w[0] + WSHIFT
        if w[0] > after + 2.5: break
    raise KeyError(word)
def SP(lead, mainword, main, after, end, pos='bot'):
    ws = lead.split(); times = []; t = after
    for x in ws:
        try: tt = wt(x, t)
        except KeyError: tt = (times[-1] + 0.12) if times else t
        times.append(tt); t = tt - WSHIFT + 0.01
    tm = wt(mainword, t if not times else t); CAP(lead, main, times[0] if times else tm, tm, end, pos, times)
# intro / chapter titles (no speech)
CAP('Rieker · новогоднее собрание', ['ИТОГИ ГОДА'], -1.0, 0.0, OFFS[1] - 0.05, 'top')
CAP('за вклад каждого', ['ГРАМОТЫ', 'И ПРЕМИИ'], OFFS[2] + 0.1, OFFS[2] + 0.45, OFFS[6] - 0.05, 'top')
CAP('и особые', ['ПОДАРКИ'], OFFS[6] + 0.1, OFFS[6] + 0.4, OFFS[9] - 0.05, 'top')
CAP('и награждаем', ['ПОБЕДИТЕЛЕЙ'], off('0341') + 0.1, off('0341') + 0.4, off('0344') - 0.05, 'top')
# speech
SP('Каждый из вас дал нам', 'частичку', ['ЧАСТИЧКУ', 'ТЕПЛА'], 2.0, OFFS[2] - 0.05)
SP('Видя вас всех', 'грамот', ['С ГРАМОТАМИ'], 33.5, 36.70)
SP('с дипломами, с', 'достижен', ['ДОСТИЖЕНИЯМИ'], 36.70, 39.65)
SP('вашими, я очень', 'рад', ['РАД'], 39.65, off('0327') - 0.05)
T1 = VO[('0354', 32.48)]; T2 = VO[('0354', 37.55)]; T3 = VO[('0354', 44.32)]
SP('и я понимаю, что уже за нами стоит', 'команд', ['КОМАНДА'], T1 - 0.1, T2 - 0.05)
SP('То есть, опять же, везде', 'человеч', ['ЧЕЛОВЕЧЕСКИЙ', 'РЕСУРС'], T2 - 0.1, T3 - 0.05)
SP('Людей нет — даже при хорошем товаре,', 'при', ['ПРИ ХОРОШЕЙ', 'ЛОКАЦИИ'], T3 - 0.1, T3 + 3.70)
SP('у нас', 'ничего', ['НИЧЕГО', 'НЕ ПОЛУЧИТСЯ'], T3 + 3.70, off('0352') - 0.05)
P = VO[('0352', 12.10)]; Q = VO[('0360', 4.86)]
SP('Всех поздравляю с наступающим', 'Новым', ['НОВЫМ ГОДОМ'], P - 0.1, off('0353') - 0.05)
SP('мысленно запустите её', 'прямо', ['ПРЯМО СЕЙЧАС'], Q - 0.1, Q + 2.08)
SP('и в 27 году вы добьётесь всех', 'наивысших', ['НАИВЫСШИХ', 'РЕЗУЛЬТАТОВ'], Q + 2.08, Q + 7.53)
SP('', 'Поздрав', ['ПОЗДРАВЛЯЮ!'], Q + 7.45, TV - 0.04)
LEAD_S = 48; LEAD_LH = 60; MAX_W = 940
TOP_Y = 250; BOT_Y = 1330
for g in CAPS:
    f = ImageFont.truetype(F_LEAD, LEAD_S); sp = f.getlength(' '); lines = [[]]; lw = [0]
    for i, w in enumerate(g['lead']):
        spr, ww, pad = white_sprite(w, LEAD_S)
        if lines[-1] and lw[-1] + sp + ww > MAX_W: lines.append([]); lw.append(0)
        if lines[-1]: lw[-1] += sp
        lines[-1].append((i, spr, ww, pad, lw[-1])); lw[-1] += ww
    size = fit_size(g['main']); g['spr'] = gold_sprite(g['main'], size)
    nl = len(lines) if g['lead'] else 0
    hm = g['spr'].shape[0] - 80
    if g['pos'] == 'top': y0 = TOP_Y
    else: y0 = BOT_Y + (2 - nl) * LEAD_LH + (2 - len(g['main'])) * size * 0.5 - (hm - size * len(g['main'])) * 0
    items = []
    for li, (L, tw) in enumerate(zip(lines, lw)):
        x0 = (W - tw) / 2
        for i, spr, ww, pad, xo in L:
            t = g['times'][i] if g['times'] else g['tl'] + 0.07 * i
            items.append(dict(spr=spr, x=x0 + xo - pad, y=y0 + li * LEAD_LH - pad, t=t))
    g['items'] = items; g['my'] = y0 + nl * LEAD_LH + 4 + g['spr'].shape[0] / 2 - 40
# nomination labels (bottom lower-third)
LABS = []
for i, s in enumerate(V):
    if s['lab']:
        spr, w, pad = white_sprite(s['lab'], 44, F_LAB, 0.75)
        if w > 960: spr, w, pad = white_sprite(s['lab'], 38, F_LAB, 0.75)
        LABS.append(dict(spr=spr, w=w, t0=OFFS[i] + 0.15, t1=OFFS[i] + s['d'] - 0.1))
def gold_bar(w, h=5):
    o = np.zeros((h + 16, w + 16, 4), np.float32); x = np.linspace(0, 1, w)
    o[8:8 + h, 8:8 + w, :3] = GOLD_T * (1 - x[:, None]) + GOLD_B * x[:, None]; o[8:8 + h, 8:8 + w, 3] = 1; return o
BAR = gold_bar(140)

def draw_overlays(fr, t):
    for g in CAPS:
        t0 = min(it['t'] for it in g['items']) if g['items'] else g['tm']; te = g['te']
        if t < t0 - 0.05 or t > te + 0.02: continue
        ex = 1 - eio((t - (te - 0.22)) / 0.22)
        for it in g['items']:
            p = (t - it['t']) / 0.32
            if p <= 0: continue
            a = eo3(p) * ex; h, w = it['spr'].shape[:2]
            blit(fr, it['spr'], it['x'] + w / 2, it['y'] + h / 2 + (1 - eo3(p)) * 12, 1.0, a)
        tm = g['tm'] - 0.06
        if t >= tm:
            p = (t - tm) / 0.45; sc = 0.80 + 0.20 * spring(p * 0.9); a = clamp((t - tm) / 0.18) * ex
            blit(fr, g['spr'], W / 2, g['my'] + (1 - eo3(p)) * 18, sc * (1 + 0.03 * (1 - ex)), a)
    for L in LABS:
        if t < L['t0'] or t > L['t1'] + 0.02: continue
        p = (t - L['t0']) / 0.4; ex = 1 - eio((t - (L['t1'] - 0.2)) / 0.2); a = eo3(p) * ex
        bw = 140 * eo3((t - L['t0']) / 0.5)
        if bw > 2: blit(fr, BAR[:, :int(bw) + 16], W / 2 - 70 + bw / 2, 1515, 1.0, a)
        blit(fr, L['spr'], W / 2, 1570 + (1 - eo3(p)) * 14, 1.0, a)

# ---------------------------------------------------------------- footage
DEC_W, DEC_H = 1188, 2112
GRADE = ("colorchannelmixer=rr=1.0:gg=0.99:bb=0.975,eq=gamma=1.05:brightness=0.008:contrast=1.09:saturation=1.16,"
         "curves=all='0/0 0.22/0.215 0.5/0.53 0.78/0.81 1/0.99',colorbalance=rm=0.012:bm=-0.015:rh=0.012:bh=-0.012")
HANDLE = 2
class Reader:
    def __init__(self, i):
        s = V[i]; self.start = s['a'] - HANDLE / FPS; n = s['n'] + 2 * HANDLE + 2
        ss = max(0.0, self.start); self.lead = int(round((ss - self.start) * FPS))
        self.p = subprocess.Popen(['ffmpeg', '-v', 'error', '-ss', f'{ss:.3f}', '-i', f'src/{s["c"]}.MOV', '-frames:v', str(n),
            '-vf', f'fps={FPS},scale={DEC_W}:{DEC_H}:flags=lanczos,unsharp=5:5:0.85:3:3:0.25,{GRADE},format=rgb24', '-an', '-f', 'rawvideo', '-'],
            stdout=subprocess.PIPE); self.buf = {}; self.k = 0
    def get(self, j):
        j = max(j, self.lead)
        while self.k + self.lead <= j:
            raw = self.p.stdout.read(DEC_W * DEC_H * 3)
            if len(raw) < DEC_W * DEC_H * 3: break
            self.buf[self.k + self.lead] = np.frombuffer(raw, np.uint8).reshape(DEC_H, DEC_W, 3); self.k += 1
            for q in [q for q in self.buf if q < self.k + self.lead - 8]: del self.buf[q]
        return self.buf[j] if j in self.buf else self.buf[max(self.buf)]
    def close(self):
        try: self.p.kill()
        except Exception: pass
def zoom_frame(img, t, s):
    z = (1.035 + 0.03 * (0.5 - 0.5 * math.cos(2 * math.pi * t / 18))) * s['z']
    sc = W * z / DEC_W; ax, ay = s['cx'], s['cy']
    tx = W / 2 - DEC_W * ax * sc; ty = H * 0.45 - DEC_H * ay * sc
    tx = min(0, max(W - DEC_W * sc, tx)); ty = min(0, max(H - DEC_H * sc, ty))
    M = np.float32([[sc, 0, tx], [0, sc, ty]])
    return cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_AREA if z < 1.2 else cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
readers = {}
def seg_frame(i, j, t):
    if i not in readers: readers[i] = Reader(i)
    return zoom_frame(readers[i].get(j + HANDLE), t, V[i]).astype(np.float32)
def footage(k):
    t = k / FPS; i = max(q for q in range(len(V)) if OFFS[q] <= t + 1e-6); pb = int(round(OFFS[i] * FPS)); j = k - pb
    A = seg_frame(i, j, t); nb = pb + V[i]['n']
    if i + 1 < len(V) and k >= nb - 2:
        w = eio((k - (nb - 2) + 0.5) / 4); A = A * (1 - w) + seg_frame(i + 1, k - nb, t) * w
    elif i > 0 and k < pb + 2:
        w = eio((k - (pb - 2) + 0.5) / 4); A = seg_frame(i - 1, k - int(round(OFFS[i - 1] * FPS)), t) * (1 - w) + A * w
    for q in [q for q in readers if q < i - 1]: readers.pop(q).close()
    return A
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
VIG = (1 - 0.10 * np.clip(((xx - W / 2) / (W * 0.75)) ** 2 + ((yy - H * 0.45) / (H * 0.70)) ** 2, 0, 1.4))[..., None]
# soft bottom gradient for subtitle legibility
BG = ((1 - 0.24 * np.clip((yy - 1250) / 650, 0, 1) ** 1.3) * (1 - 0.16 * np.clip((560 - yy) / 560, 0, 1) ** 1.5))[..., None]
rng = np.random.default_rng(3); GRAIN = [rng.normal(0, 1.6, (H // 2, W // 2)).astype(np.float32) for _ in range(6)]
def finish(fr, k):
    fr *= VIG; fr += cv2.resize(GRAIN[k % 6], (W, H))[..., None]; return fr

# ---------------------------------------------------------------- end card
def load_logo(p, width):
    im = Image.open(p).convert('RGBA'); h = int(im.height * width / im.width); im = im.resize((width, h), Image.LANCZOS)
    pad = 40; can = Image.new('RGBA', (width + 2 * pad, h + 2 * pad), (0, 0, 0, 0))
    sh = Image.new('L', can.size, 0); sh.paste(im.split()[3], (pad, pad + 8)); sh = sh.filter(ImageFilter.GaussianBlur(12))
    shadow = Image.new('RGBA', can.size, (0, 0, 0, 0)); shadow.putalpha(sh.point(lambda v: int(v * 0.45)))
    can.alpha_composite(shadow); can.alpha_composite(im, (pad, pad)); a = np.array(can).astype(np.float32); a[..., 3] /= 255; return a
END_BG = None
def end_bg():
    global END_BG
    if END_BG is None:
        last = footage(int(round(TV * FPS)) - 1); END_BG = cv2.GaussianBlur(last, (0, 0), 36) * 0.55 + np.array([40, 28, 18], np.float32) * 0.45
    return END_BG
END_R = load_logo('assets/rieker_circle.png', 280)
END_T = gold_sprite(['С НОВЫМ', '2027 ГОДОМ'], 112)
END_S, _, _ = white_sprite('спасибо каждому за этот год', 50)
def flake(r):
    n = int(r * 6) | 1; im = Image.new('L', (n, n), 0); ImageDraw.Draw(im).ellipse((n / 2 - r, n / 2 - r, n / 2 + r, n / 2 + r), fill=255)
    m = np.array(im.filter(ImageFilter.GaussianBlur(r * 0.6))).astype(np.float32) / 255
    o = np.zeros((n, n, 4), np.float32); o[..., :3] = (255, 246, 225); o[..., 3] = m; return o
srng = np.random.default_rng(11)
SNOW = [dict(x=srng.uniform(0, W), y=srng.uniform(-200, H), r=srng.uniform(3, 9), v=srng.uniform(60, 150), ph=srng.uniform(0, 6)) for _ in range(80)]
FLK = {}
def snow(fr, u, alpha):
    for f in SNOW:
        r = round(f['r']); FLK.setdefault(r, flake(r))
        y = (f['y'] + f['v'] * u) % (H + 200) - 100; x = f['x'] + 22 * math.sin(u * 1.3 + f['ph'])
        blit(fr, FLK[r], x, y, 1.0, alpha * (0.35 + 0.05 * r))
def end_card(t):
    u = t - TV; fr = end_bg().copy(); snow(fr, u, clamp(u / 0.6))
    for spr, cy, d in ((END_R, 620, 0.25), (END_T, 990, 0.45), (END_S, 1225, 0.7)):
        p = (u - d) / 0.6
        if p <= 0: continue
        sc = spring(p * 1.1) if spr is END_R else 1.12 - 0.12 * eo3(p * 1.5)
        blit(fr, spr, W / 2, cy + (1 - eo3(p)) * 26, max(0.02, sc), clamp(p * 3) * (1 - eio((u - (END - 0.35)) / 0.35)))
    return fr

def frame(k):
    t = k / FPS
    if t < TV - 1e-6:
        fr = footage(k); fr *= BG; draw_overlays(fr, t)
    else:
        fr = end_card(t); u = t - TV
        if u < 0.35:
            last = footage(int(round(TV * FPS)) - 1); w = eio(u / 0.35); fr = cv2.GaussianBlur(last, (0, 0), 1 + 30 * w) * (1 - w) + fr * w
    return np.clip(finish(fr, k), 0, 255).astype(np.uint8)

if __name__ == '__main__':
    if sys.argv[1] == '--still':
        for t in [float(x) for x in sys.argv[2].split(',')]:
            readers.clear(); END_BG = None
            Image.fromarray(frame(int(round(t * FPS)))).save(f'qc/still_{t:05.2f}.jpg', quality=90)
            for r in list(readers.values()): r.close()
        sys.exit()
    out = sys.argv[1]; t0 = float(sys.argv[2]) if len(sys.argv) > 2 else 0; t1 = float(sys.argv[3]) if len(sys.argv) > 3 else TT
    k0, k1 = int(round(t0 * FPS)), int(round(t1 * FPS))
    enc = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
                            '-c:v', 'libx264', '-preset', 'medium', '-crf', '14', '-pix_fmt', 'yuv420p', out], stdin=subprocess.PIPE)
    for k in range(k0, k1):
        enc.stdin.write(frame(k).tobytes())
        if k % 100 == 0: print('frame', k, '/', k1, flush=True)
    enc.stdin.close(); enc.wait(); print('done', out)
