FPS = 25
# (clip, src_in, src_out)  — edges checked on 20 ms energy maps (right channel)
SEGS = [("2837", 1.28, 6.45), ("2844", 19.22, 28.40), ("2849", 3.90, 10.60), ("2850", 1.04, 6.36)]
# snap to frames
SEGS = [(c, round(a * FPS) / FPS, round(b * FPS) / FPS) for c, a, b in SEGS]
END = 2.4
def offsets():
    o = []; t = 0.0
    for c, a, b in SEGS: o.append(t); t += b - a
    return o, t
