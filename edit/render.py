"""Beat-synced vertical (1080x1920) phonk edit renderer.
usage: python3 render.py START END OUT.mp4   (frame range, so it can run in parallel)
"""
import sys, json, subprocess, bisect, os
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import imageio_ffmpeg

W, H, FPS = 1080, 1920, 30
HERE = os.path.dirname(os.path.abspath(__file__))
ev = json.load(open(os.path.join(HERE, "beats.json")))
BPM = ev["bpm"]; SPB = 60 / BPM; BAR = 4 * SPB
END = ev["end"]; TOTAL = int(END * FPS)
kicks = sorted(ev["kick"]); snares = sorted(ev["snare"]); drops = ev["drops"]
beat = lambda b: b * SPB

IMGS = {}
for i in range(1, 9):
    im = Image.open(os.path.join(HERE, "..", "frames", f"{i}.jpg")).convert("RGB")
    iw, ih = im.size; tr = 1152 / 2048
    if iw / ih > tr: nw = int(ih * tr); im = im.crop(((iw - nw) // 2, 0, (iw - nw) // 2 + nw, ih))
    else: nh = int(iw / tr); im = im.crop((0, (ih - nh) // 2, iw, (ih - nh) // 2 + nh))
    im = im.resize((1152, 2048), Image.LANCZOS)
    IMGS[i] = (im, im.transpose(Image.FLIP_LEFT_RIGHT))
SRC_W, SRC_H = IMGS[1][0].size

# ---------------- shot list (in beats) ----------------
rs = np.random.default_rng(11)
def shuffled(n, avoid, pool=(1, 2, 3, 4, 5, 6, 7, 8)):
    out = []; last = avoid
    for _ in range(n):
        c = [p for p in pool if p != last]
        last = int(rs.choice(c)); out.append(last)
    return out

cuts = [(0, 1), (4, 6), (8, 2), (10, 4), (12, 7), (13, 3), (14, 1), (15, 8)]
step = 1
b = 16
seq = shuffled(16, 8); seq[0] = 6
for i in range(16): cuts.append((16 + i, seq[i]))
cuts += [(32, 8), (36, 6)]
cuts += [(40, 2), (42, 7), (44, 4), (45, 3), (46, 1), (46.5, 5), (47, 8)]
seq = shuffled(12, 8); seq[0] = 1
for i in range(12): cuts.append((48 + i, seq[i]))
seq = shuffled(8, seq[-1])
for i in range(8): cuts.append((60 + i * 0.5, seq[i]))
cuts.append((64, 6))
cut_t = [beat(c[0]) for c in cuts]
shot_params = []
for i, (_, img) in enumerate(cuts):
    shot_params.append(dict(img=img, flip=bool(rs.integers(0, 2)), dx=float(rs.uniform(-1, 1)), dy=float(rs.uniform(-1, 1)),
                            zin=bool(rs.integers(0, 3) > 0)))
shot_end = cut_t[1:] + [END]

# ---------------- text events (in beats) ----------------
TEXTS = [
    (1.0, 6.0, "ZOLO", 300, 0.70, (255, 255, 255)),
    (2.0, 6.0, "FIND LIXONG", 96, 0.79, (255, 40, 50)),
    (16, 18, "ZOLO", 430, 0.50, (255, 255, 255)),
    (24, 26, "FIND", 380, 0.50, (255, 255, 255)),
    (26, 28, "LIXONG", 300, 0.50, (255, 40, 50)),
    (32, 36, "FIND", 440, 0.40, (255, 40, 50)),
    (34, 40, "LIXONG", 300, 0.54, (255, 255, 255)),
    (48, 50, "ZOLO", 430, 0.50, (255, 255, 255)),
    (56, 58, "FIND", 380, 0.50, (255, 255, 255)),
    (58, 60, "LIXONG", 300, 0.50, (255, 40, 50)),
    (64, 99, "ZOLO", 380, 0.42, (255, 255, 255)),
    (64.5, 99, "PHONK EDIT", 84, 0.58, (255, 40, 50)),
]
FONTS = {}
def font(sz):
    sz = int(sz)
    if sz not in FONTS: FONTS[sz] = ImageFont.truetype(os.path.join(HERE, "Anton-Regular.ttf"), sz)
    return FONTS[sz]

def text_mask(txt, sz, spacing=0):
    f = font(sz)
    bb = f.getbbox(txt, stroke_width=0)
    tw = bb[2] - bb[0] + 20; th = bb[3] - bb[1] + 20
    m = Image.new("L", (tw, th), 0)
    d = ImageDraw.Draw(m)
    d.text((10 - bb[0], 10 - bb[1]), txt, font=f, fill=255)
    return np.asarray(m, dtype=np.float32) / 255.0

def paste_mask(canvas, mask, cx, cy, color, gain=1.0, shadow=True):
    h, w = mask.shape
    x0 = int(cx - w / 2); y0 = int(cy - h / 2)
    xs0, ys0 = max(x0, 0), max(y0, 0); xs1, ys1 = min(x0 + w, W), min(y0 + h, H)
    if xs1 <= xs0 or ys1 <= ys0: return
    m = mask[ys0 - y0:ys1 - y0, xs0 - x0:xs1 - x0, None] * gain
    reg = canvas[ys0:ys1, xs0:xs1]
    reg *= (1 - m)
    reg += m * np.array(color, dtype=np.float32)

# ---------------- precomputed ----------------
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
r = np.sqrt(((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2)
VIG = np.clip(1.25 - 0.55 * r ** 1.6, 0.25, 1.0)[..., None].astype(np.float32)
del yy, xx, r

def last_before(arr, t):
    i = bisect.bisect_right(arr, t) - 1
    return (t - arr[i]) if i >= 0 else 99.0

def section(t):
    bar = t / BAR
    if bar < 4: return "intro"
    if bar < 8: return "drop"
    if bar < 10: return "break"
    if bar < 12: return "rise"
    if bar < 16: return "drop2"
    return "end"

def render(i):
    t = i / FPS
    rng = np.random.default_rng(1000 + i)
    sec = section(t)
    si = bisect.bisect_right(cut_t, t) - 1
    sp = shot_params[si]
    t0, t1 = cut_t[si], shot_end[si]
    prog = float(np.clip((t - t0) / max(t1 - t0, 1e-3), 0, 1))
    dk = last_before(kicks, t); ds = last_before(snares, t); dc = t - t0
    dd = min([abs(t - d) if t >= d else 99 for d in drops] + [99])
    dd = min([(t - d) for d in drops if t >= d] + [99])
    bar_pos = (t % BAR) / SPB            # beat inside bar
    gap = (sec in ("intro", "rise")) and (t // BAR) in (3, 11) and bar_pos >= 3.0

    # --- zoom / pan
    loud = sec in ("drop", "drop2")
    if sec == "intro": base = 1.04 + 0.22 * prog
    elif sec == "break": base = 1.02 + 0.30 * prog
    elif sec == "rise": base = 1.10 + 0.25 * prog
    else: base = (1.10 + 0.10 * prog) if sp["zin"] else (1.30 - 0.12 * prog)
    punch = np.exp(-dk * 16) * (0.13 if loud else 0.05) + np.exp(-dc * 14) * (0.12 if loud else 0.0)
    z = base + punch
    if gap:
        g = (bar_pos - 3.0) / 1.0
        z += 0.5 * g ** 2
    w = SRC_W / z; h = SRC_H / z
    mx = (SRC_W - w) / 2; my = (SRC_H - h) / 2
    shake = (np.exp(-ds * 14) * (26 if loud else 8) + np.exp(-dd * 8) * 40) if (loud or dd < 1) else 0
    ox = sp["dx"] * mx * (prog * 0.8) + rng.uniform(-1, 1) * shake
    oy = sp["dy"] * my * (prog * 0.8) + rng.uniform(-1, 1) * shake
    cx = np.clip(SRC_W / 2 + ox, w / 2, SRC_W - w / 2); cy = np.clip(SRC_H / 2 + oy, h / 2, SRC_H - h / 2)
    im = IMGS[sp["img"]][1 if sp["flip"] else 0]
    bx0 = max(0.0, cx - w / 2); by0 = max(0.0, cy - h / 2)
    bx1 = min(float(SRC_W), cx + w / 2); by1 = min(float(SRC_H), cy + h / 2)
    fr = im.resize((W, H), Image.BILINEAR, box=(bx0, by0, bx1, by1))
    x = np.asarray(fr, dtype=np.float32)

    # --- whip blur after cut
    if dc < 0.14 and si > 0 and sec != "intro":
        amt = int(160 * (1 - dc / 0.14) ** 1.5)
        if amt > 4:
            acc = x.copy()
            for k in range(1, 5): acc += np.roll(x, int(amt * k / 4), axis=0)
            x = acc / 5

    # --- color grade
    gray = x.mean(axis=2, keepdims=True)
    if sec == "intro":
        sat, bri, tint = 0.75, 0.80, np.array([1.05, 0.9, 0.95], np.float32)
        sat = 0.6 + 0.5 * min(t / BAR / 4 * 1.0, 1)
    elif sec == "break":
        sat, bri, tint = 0.15, 0.85, np.array([1.25, 0.55, 0.6], np.float32)
    elif sec == "rise":
        sat, bri, tint = 0.9, 0.9, np.array([1.1, 0.8, 0.85], np.float32)
    else:
        sat, bri, tint = 1.3, 1.0, np.array([1.0, 1.0, 1.0], np.float32)
    x = (gray + (x - gray) * sat) * tint * bri
    x = (x - 128) * (1.18 if loud else 1.08) + 128
    if gap: x *= 1.0 - 0.6 * ((bar_pos - 3.0) ** 1.2)
    # red pulse on kicks
    if loud:
        x[..., 0] += 38 * np.exp(-dk * 12)
    # --- rgb split
    split = int(np.exp(-dk * 14) * (30 if loud else 8) + np.exp(-ds * 10) * 14 + (22 if dc < 0.07 and loud else 0))
    if sec == "rise": split += int(6 + 20 * (t / BAR - 10) / 2 * abs(np.sin(t * 40)))
    if split > 1:
        x[..., 0] = np.roll(x[..., 0], split, axis=1)
        x[..., 2] = np.roll(x[..., 2], -split, axis=1)
    # --- glitch slices
    gl = (np.exp(-ds * 12) > 0.35 and loud) or (sec == "rise" and rng.random() < 0.4) or (dd < 0.12)
    if gl:
        for _ in range(int(rng.integers(4, 10))):
            y0 = int(rng.integers(0, H - 80)); hh = int(rng.integers(20, 140)); dx = int(rng.integers(-110, 110))
            x[y0:y0 + hh] = np.roll(x[y0:y0 + hh], dx, axis=1)
            if rng.random() < 0.4: x[y0:y0 + hh // 3, :, 1:] *= 0.3
    # --- vignette + grain
    x *= VIG
    x += rng.standard_normal((H, W, 1), dtype=np.float32) * 9
    # scanlines subtle
    x[::4] *= 0.93

    # --- text
    for (b0, b1, txt, sz, yf, col) in TEXTS:
        tb0, tb1 = beat(b0), beat(b1)
        if tb0 <= t < tb1:
            lt = t - tb0
            pop = np.exp(-lt * 10)
            s = sz * (1 + 0.35 * pop + 0.10 * np.exp(-dk * 14))
            jit = (rng.uniform(-1, 1, 2) * (4 + 14 * np.exp(-ds * 12))) if loud or sec == "break" else rng.uniform(-1, 1, 2) * 2
            if sz < 120:
                s = sz
            flick = 1.0
            if sec == "intro" or sec == "break":
                flick = 1.0 if (int(t * 24) % 9 != 0) else 0.35
            if t > END - 0.9: flick *= max(0, (END - t) / 0.9)
            m = text_mask(txt, s)
            cxx, cyy = W / 2 + jit[0], H * yf + jit[1]
            # glitch ghosts
            paste_mask(x, m, cxx - 9, cyy, (255, 0, 60), 0.65 * flick)
            paste_mask(x, m, cxx + 9, cyy, (0, 255, 200), 0.55 * flick)
            paste_mask(x, m, cxx, cyy, col, 1.0 * flick)

    # --- flashes
    fl = 0.0
    fl = max(fl, 0.55 * np.exp(-ds * 20) if loud else 0)
    fl = max(fl, 0.20 * np.exp(-dk * 20) if loud else 0)
    fl = max(fl, 0.30 * np.exp(-dc * 25) if loud else 0)
    if dd < 0.25: fl = max(fl, 1.0 * np.exp(-dd * 14))
    if t < 0.5: x *= min(t / 0.5, 1) ** 1.2
    if t >= END - 0.6: x *= max(0, (END - t) / 0.6)
    if fl > 0.01: x = x + (255 - x) * fl
    # invert flash on drop hit (first 2 frames) and drop-2 snares
    if (dd < 2.2 / FPS) or (sec == "drop2" and ds < 1.2 / FPS and (t // BAR) >= 14):
        x = 255 - x
    return np.clip(x, 0, 255).astype(np.uint8)

if __name__ == "__main__":
    a, b_, out = int(sys.argv[1]), min(int(sys.argv[2]), TOTAL), sys.argv[3]
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    p = subprocess.Popen([ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
                          "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p", "-g", "30", out],
                         stdin=subprocess.PIPE)
    for i in range(a, b_):
        p.stdin.write(render(i).tobytes())
        if i % 30 == 0: print("frame", i, "/", b_, flush=True)
    p.stdin.close(); p.wait()
    print("done", out, "total frames", TOTAL)
