FPS = 30
# single source clip; cuts only inside pauses (20 ms energy map on DFN voice)
CUTS = [(1.80, 1.9667), (3.4333, 3.60), (7.1667, 7.2333), (13.5667, 13.6667), (26.50, 26.6333), (35.50, 35.60)]
SRC_END = 36.8667
def _segs():
    s, a = [], 0.0
    for c0, c1 in CUTS: s.append(("raw", a, c0)); a = c1
    s.append(("raw", a, SRC_END)); return s
SEGS = [(c, round(a * FPS) / FPS, round(b * FPS) / FPS) for c, a, b in _segs()]
END = 2.6
def offsets():
    o = []; t = 0.0
    for c, a, b in SEGS: o.append(t); t += b - a
    return o, t
