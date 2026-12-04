"""Original drift-phonk track synth (no samples, no copyright). Outputs track.wav + beats.json"""
import json, wave
import numpy as np
from scipy.signal import butter, lfilter, fftconvolve

SR = 44100
BPM = 140
SPB = 60 / BPM
STEP = SPB / 4
BARS = 16
TAIL = 2.2
N = int(SR * (BARS * 16 * STEP + TAIL))
rng = np.random.default_rng(7)

L = np.zeros(N); R = np.zeros(N)
pad_bus = np.zeros(N); verb_bus = np.zeros(N)
kick_env_times = []

def bp(x, lo, hi, order=2):
    b, a = butter(order, [lo / (SR / 2), hi / (SR / 2)], btype="band"); return lfilter(b, a, x)
def hp(x, f):
    b, a = butter(2, f / (SR / 2), btype="high"); return lfilter(b, a, x)
def lp(x, f, order=2):
    b, a = butter(order, min(f, SR / 2 - 100) / (SR / 2), btype="low"); return lfilter(b, a, x)

def put(bus, x, t, gain=1.0, pan=0.0):
    i = int(t * SR)
    if i >= N: return
    x = x[: N - i]
    if bus is None:
        L[i:i + len(x)] += x * gain * (1 - max(pan, 0)); R[i:i + len(x)] += x * gain * (1 + min(pan, 0))
    else:
        bus[i:i + len(x)] += x * gain

def kick():
    t = np.arange(int(SR * 0.4)) / SR
    f = 48 + 130 * np.exp(-t * 28)
    ph = 2 * np.pi * np.cumsum(f) / SR
    x = np.sin(ph) * np.exp(-t * 9)
    x += 0.4 * hp(rng.standard_normal(len(t)), 3000) * np.exp(-t * 150)
    return np.tanh(x * 2.2) * 0.9

def bass808(f0, dur, f1=None):
    n = int(SR * dur); t = np.arange(n) / SR
    f = np.full(n, f0, dtype=float)
    if f1:
        s = int(n * 0.35); f[s:] = np.linspace(f0, f1, n - s)
        f[:s] = f0
    f = f * (1 + 0.6 * np.exp(-t * 40) * 0.2)
    ph = 2 * np.pi * np.cumsum(f) / SR
    env = np.minimum(t / 0.004, 1) * np.exp(-t * (2.4 if dur > 0.5 else 3.5))
    x = np.sin(ph) + 0.25 * np.sin(2 * ph)
    x = np.tanh(x * 2.6 * env) * 0.8
    return x * np.minimum((dur - t) / 0.03, 1).clip(0, 1)

def clap():
    out = np.zeros(int(SR * 0.45)); t = np.arange(len(out)) / SR
    for d in (0, 0.011, 0.022):
        i = int(d * SR)
        n = bp(rng.standard_normal(len(out) - i), 900, 5500) * np.exp(-t[: len(out) - i] * 60)
        out[i:] += n * 0.6
    tail = bp(rng.standard_normal(len(out)), 800, 4000) * np.exp(-t * 14) * 0.5
    snare_body = np.sin(2 * np.pi * 190 * t) * np.exp(-t * 28) * 0.5
    return np.tanh((out + tail + snare_body) * 1.5) * 0.8

def hat(open_=False):
    n = int(SR * (0.25 if open_ else 0.06)); t = np.arange(n) / SR
    return hp(rng.standard_normal(n), 7500) * np.exp(-t * (18 if open_ else 90)) * 0.35

def cowbell(freq):
    n = int(SR * 0.35); t = np.arange(n) / SR
    x = np.sign(np.sin(2 * np.pi * freq * t)) + np.sign(np.sin(2 * np.pi * freq * 1.4983 * t))
    x = bp(x, 500, 4200, 2) * (np.exp(-t * 22) * 0.75 + np.exp(-t * 7) * 0.25)
    return np.tanh(x * 1.2) * 0.55

def pad_note(freq, dur):
    n = int(SR * dur); t = np.arange(n) / SR
    x = np.zeros(n)
    for d in (-0.012, 0.0, 0.012):
        x += 2 * ((t * freq * (1 + d)) % 1) - 1
    x = lp(x, 900) * np.minimum(t / 0.6, 1) * np.minimum((dur - t) / 0.4, 1).clip(0, 1)
    return x * 0.06

def riser(dur):
    n = int(SR * dur); t = np.arange(n) / SR
    x = rng.standard_normal(n)
    out = np.zeros(n); seg = 2048
    for i in range(0, n, seg):
        fc = 300 * (40 ** (i / n))
        out[i:i + seg] = lp(x[i:i + seg], min(fc, 18000), 1)
    sweep = np.sin(2 * np.pi * np.cumsum(200 + 1800 * (t / dur) ** 2) / SR) * 0.4
    return (out * 0.5 + sweep) * (t / dur) ** 1.7 * 0.55

def impact():
    n = int(SR * 1.8); t = np.arange(n) / SR
    x = np.sin(2 * np.pi * np.cumsum(70 * np.exp(-t * 2.5) + 28) / SR) * np.exp(-t * 2.2)
    x += hp(rng.standard_normal(n), 2000) * np.exp(-t * 4) * 0.25
    return np.tanh(x * 1.6) * 0.9

def midi(m): return 440 * 2 ** ((m - 69) / 12)

# ---- arrangement (F minor) ----
bar_t = lambda b: b * 16 * STEP
st_t = lambda b, s: b * 16 * STEP + s * STEP

COW_A = [(0, 77), (3, 77), (6, 80), (10, 79), (12, 77)]
COW_B = [(0, 77), (3, 77), (6, 84), (8, 82), (10, 80), (12, 79)]
CHORDS = [[41, 53, 56, 60], [37, 49, 56, 61], [39, 51, 55, 58], [36, 48, 55, 60]]  # Fm, Dbmaj, Eb, Cm
BASS = [  # per bar: (step, midi, dur_steps, slide_to_midi)
    [(0, 29, 5, None), (6, 29, 3, None), (10, 32, 3, 29), (14, 27, 2, None)],
    [(0, 25, 5, None), (6, 25, 3, None), (10, 28, 3, 25), (14, 30, 2, None)],
    [(0, 27, 5, None), (6, 27, 3, None), (10, 30, 3, 27), (14, 29, 2, None)],
    [(0, 24, 5, None), (6, 24, 3, None), (10, 27, 3, 24), (14, 22, 2, 24)],
]
KICKS = [0, 6, 10, 14]
DROPS = [4, 12]
BREAK = [8, 9]
RISERS = [3, 11]

events = {"kick": [], "snare": [], "hat": [], "cow": [], "drops": [], "bpm": BPM}

for b in range(BARS):
    in_drop = (4 <= b <= 7) or (12 <= b <= 15)
    in_break = b in BREAK
    in_intro = b < 4 or b == 10 or b == 11
    gap = b in (3, 11)  # last beat silent before drop
    # pad
    chord = CHORDS[b % 4]
    for m in chord:
        put(pad_bus, pad_note(midi(m), 16 * STEP + 0.3), bar_t(b))
    # cowbell
    pat = COW_A if b % 2 == 0 else COW_B
    for s, m in pat:
        if gap and s >= 12: continue
        g = 0.55 if in_intro or in_break else 0.9
        put(None, cowbell(midi(m)), st_t(b, s), g * 0.8, pan=0.15)
        put(verb_bus, cowbell(midi(m)), st_t(b, s), g * 0.5)
        events["cow"].append(st_t(b, s))
    # drums
    if in_drop:
        ks = KICKS + ([15] if b in (7, 15) else [])
        for s in ks:
            put(None, kick(), st_t(b, s), 1.0); events["kick"].append(st_t(b, s))
        for s in (4, 12):
            put(None, clap(), st_t(b, s), 0.85); put(verb_bus, clap(), st_t(b, s), 0.4)
            events["snare"].append(st_t(b, s))
        for s in range(16):
            roll = (b % 4 == 3 and s >= 12) or (b >= 12 and s in (7, 15))
            if s % 2 == 0 or roll:
                put(None, hat(s == 14 and b % 2 == 1), st_t(b, s), 0.7 if s % 4 else 0.9, pan=-0.2)
                events["hat"].append(st_t(b, s))
        for s, m, d, sl in BASS[b % 4]:
            put(None, bass808(midi(m), d * STEP, midi(sl) if sl else None), st_t(b, s), 1.0)
    elif in_break:
        put(None, kick(), st_t(b, 0), 0.8); events["kick"].append(st_t(b, 0))
        put(None, bass808(midi(BASS[b % 4][0][1]), 8 * STEP), st_t(b, 0), 0.8)
        if b == 9:
            for s in range(0, 16, 2): put(None, hat(), st_t(b, s), 0.5 + s * 0.02)
    else:
        for s in (0, 8):
            if not gap or s < 8:
                put(None, kick(), st_t(b, s), 0.7); events["kick"].append(st_t(b, s))
        if b >= 2:
            for s in range(0, 16, 4):
                if not (gap and s >= 12): put(None, hat(), st_t(b, s), 0.45)
    if b in DROPS:
        put(None, impact(), bar_t(b), 0.9); events["drops"].append(bar_t(b))
    if b in RISERS:
        put(None, riser(4 * SPB - STEP), bar_t(b) + 0.0, 0.8)
# outro hit
put(None, impact(), bar_t(BARS), 0.9)
put(None, bass808(midi(29), 2.0), bar_t(BARS), 0.9)
put(None, kick(), bar_t(BARS), 1.0)
events["kick"].append(bar_t(BARS)); events["end"] = bar_t(BARS) + TAIL

# sidechain pads from kicks
duck = np.ones(N)
for t in events["kick"]:
    i = int(t * SR); L_ = int(0.22 * SR)
    seg = duck[i:i + L_]; seg *= np.minimum(1, 0.35 + np.linspace(0, 1, len(seg)) ** 1.5)
pad_bus *= duck

# reverb
ir_n = int(SR * 1.6); ti = np.arange(ir_n) / SR
ir = rng.standard_normal(ir_n) * np.exp(-ti * 3.2); ir = lp(ir, 5000)
rev = fftconvolve(verb_bus + pad_bus * 0.3, ir)[:N] * 0.06
L_out = L + pad_bus + rev; R_out = R + pad_bus + rev
# stereo widening of pad
R_out = R_out + 0.0
mix = np.stack([L_out, R_out], 1)
mix = np.tanh(mix * 1.0)
mix /= np.abs(mix).max() / 0.89
# fade tail
fade = int(0.6 * SR); mix[-fade:] *= np.linspace(1, 0, fade)[:, None]
pcm = (mix * 32767).astype(np.int16)
with wave.open("track.wav", "wb") as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes(pcm.tobytes())
json.dump(events, open("beats.json", "w"), indent=1)
print("dur", N / SR, "kicks", len(events["kick"]))
