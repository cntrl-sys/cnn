#!/usr/bin/env python3
"""
Bildgenerator fuer das CNN-Referat.
Zeichnet Katzen, Hunde und Voegel im flachen Vektor-Stil der Praesentation
(Marine-Outline, helle Pastell-Hintergruende) und speichert sie als PNG.

Aufruf (nur Pillow noetig:  pip install pillow):
    python gen_dataset.py                       # 160 Train + 40 Test je Klasse
    python gen_dataset.py --train 1500 --test 300 --size 128 --seed 7

Ordnerstruktur:  dataset/train/<klasse>/  und  dataset/test/<klasse>/
"""
import argparse, json, math, os, random
from PIL import Image, ImageDraw

N = 768            # interne Zeichenflaeche
K = N / 600.0      # Skalierung: Koordinaten sind in einem 600x600-Raum

def hx(s): return tuple(int(s[i:i+2], 16) for i in (0, 2, 4))
def shade(c, f): return tuple(max(0, min(255, int(v * f))) for v in c)
def mix(a, b, t): return tuple(int(a[i] * (1 - t) + b[i] * t) for i in range(3))

BGS = [hx(x) for x in ("E2F0F5", "DCEBF4", "E6F2F7", "E0EEF0", "E8F1F8", "DDE9F3", "E4F3EE", "EAF0F6")]
PINK, NOSE = hx("F2A5AF"), hx("EB788C")
WHISK = hx("4A5068")
INK = hx("0F0F14")
WHITE = (255, 255, 255)

class Pen:
    def __init__(self):
        self.im = Image.new("RGBA", (N, N), (0, 0, 0, 0))
        self.d = ImageDraw.Draw(self.im)
    def pts(self, p): return [(x * K, y * K) for x, y in p]
    def poly(self, p, fill, line=None, w=5):
        p = self.pts(p)
        self.d.polygon(p, fill=fill)
        if line: self.d.line(p + [p[0]], fill=line, width=int(w * K), joint="curve")
    def ell(self, cx, cy, rx, ry, fill, line=None, w=5, ang=0):
        p = []
        for i in range(64):
            t = 2 * math.pi * i / 64
            x, y = rx * math.cos(t), ry * math.sin(t)
            a = math.radians(ang)
            p.append((cx + x * math.cos(a) - y * math.sin(a), cy + x * math.sin(a) + y * math.cos(a)))
        self.poly(p, fill, line, w)
    def line(self, p, col, w=4):
        self.d.line(self.pts(p), fill=col, width=int(w * K), joint="curve")
    def arc(self, cx, cy, rx, ry, a0, a1, col, w=4):
        self.d.arc([(cx - rx) * K, (cy - ry) * K, (cx + rx) * K, (cy + ry) * K], a0, a1, fill=col, width=int(w * K))

def jit(r, v): return r.uniform(-v, v)

# ------------------------------------------------------------------ KATZE
def cat(r):
    fur = hx(r.choice(["EC9C4E", "EC9C4E", "9AA3AE", "4F4F5C", "F0DDB8", "F2EEE6", "B07A44", "D98A3D"]))
    ol = shade(fur, 0.52)
    p = Pen()
    cx, cy = 300 + jit(r, 8), 322 + jit(r, 8)
    rx, ry = 190 + jit(r, 18), 200 + jit(r, 14)
    tilt = r.uniform(-12, 12)
    tip = 235 + jit(r, 30)  # wie hoch die Ohren gehen
    for s in (-1, 1):
        ex = cx + s * (rx * 0.80)
        tipx, tipy = cx + s * (rx * 0.80 + jit(r, 14) - 10), cy - ry - tip * 0.22 + jit(r, 14)
        outer = [(tipx, tipy), (cx + s * (rx * 0.93), cy - 60), (cx + s * (rx * 0.22), cy - ry * 0.9)]
        p.poly(outer, fur, ol, 7)
        inner = [(tipx - s * 8, tipy + 44), (cx + s * (rx * 0.80), cy - 90), (cx + s * (rx * 0.38), cy - ry * 0.80)]
        p.poly(inner, PINK)
    p.ell(cx, cy, rx, ry, fur, ol, 7)
    if r.random() < 0.65:
        sc = shade(fur, 0.72)
        for dx in (-45, 0, 45):
            p.line([(cx + dx, cy - ry + 45 + abs(dx) * 0.2), (cx + dx * 1.25, cy - ry + 95)], sc, 12)
    eyec = hx(r.choice(["4E9E64", "4E9E64", "D9A23A", "4A90C8", "6AB04C"]))
    ex_, ey_ = rx * 0.40, -ry * 0.06 + jit(r, 8)
    er = 1 + jit(r, 0.1)
    for s in (-1, 1):
        x, y = cx + s * ex_, cy + ey_
        p.ell(x, y, 42 * er, 50 * er, WHITE, ol, 5)
        p.ell(x, y, 30 * er, 32 * er, eyec)
        p.ell(x, y, 8 * er, 25 * er, INK)
        p.ell(x + 12, y - 14, 5, 5, WHITE)
    ny = cy + ry * 0.22
    p.poly([(cx - 20, ny), (cx + 20, ny), (cx, ny + 22)], NOSE, ol, 4)
    p.line([(cx, ny + 22), (cx, ny + 50)], ol, 4)
    p.arc(cx - 20, ny + 50, 20, 14, 0, 180, ol, 5)
    p.arc(cx + 20, ny + 50, 20, 14, 0, 180, ol, 5)
    for s in (-1, 1):
        for k in range(3):
            y0 = ny + 14 + k * 20
            ang = (-9 + k * 9) + jit(r, 4)
            L = 150 + jit(r, 25)
            p.line([(cx + s * 95, y0), (cx + s * (95 + L * math.cos(math.radians(ang))), y0 + L * math.sin(math.radians(ang)) * s * s)], WHISK, 3)
    return p.im, tilt

# ------------------------------------------------------------------ HUND
def dog(r):
    fur = hx(r.choice(["9C6B3E", "D2A468", "3C3C42", "F2EFE8", "E0A94A", "8F8F98", "B8844B"]))
    ol = shade(fur, 0.5)
    ear = shade(fur, 0.72) if sum(fur) > 250 else shade(fur, 1.35)
    muz = mix(fur, hx("F4E9D8"), 0.65)
    p = Pen()
    cx, cy = 300 + jit(r, 8), 305 + jit(r, 8)
    rx, ry = 172 + jit(r, 14), 188 + jit(r, 12)
    tilt = r.uniform(-10, 10)
    droop = r.uniform(12, 32)
    for s in (-1, 1):
        p.ell(cx + s * (rx + 6), cy - 10 + 30, 58 + jit(r, 8), 118 + jit(r, 12), ear, ol, 7, ang=s * droop)
    p.ell(cx, cy, rx, ry, fur, ol, 7)
    if r.random() < 0.45:  # Fleck ums Auge
        s = r.choice((-1, 1))
        p.ell(cx + s * 70, cy - 15, 62, 56, ear)
    for s in (-1, 1):
        x, y = cx + s * 68, cy - 22
        p.ell(x, y, 24, 26, INK)
        p.ell(x + 7, y - 9, 7, 7, WHITE)
        if r.random() < 0.5:
            p.ell(x, y - 52, 18, 8, shade(ear, 0.9))
    p.ell(cx, cy + 88, 108 + jit(r, 8), 84 + jit(r, 6), muz, ol, 5)
    if r.random() < 0.55:
        p.ell(cx, cy + 168, 30, 34, hx("F08A9A"), ol, 4)
    p.line([(cx, cy + 105), (cx, cy + 132)], ol, 5)
    p.arc(cx - 32, cy + 125, 32, 22, 0, 180, ol, 5)
    p.arc(cx + 32, cy + 125, 32, 22, 0, 180, ol, 5)
    p.ell(cx, cy + 70, 46, 30, INK, None)
    p.ell(cx - 12, cy + 62, 10, 6, hx("5A5A66"))
    return p.im, tilt

# ------------------------------------------------------------------ VOGEL
def bird(r):
    body = hx(r.choice(["4A8FD6", "D9534F", "F2C94C", "5DB36B", "8E99A8", "9B6FD0", "F08A3C"]))
    ol = shade(body, 0.5)
    belly = mix(body, WHITE, 0.55)
    beak = hx(r.choice(["F29B2E", "F29B2E", "E8B23A", "D9553A"]))
    wing = shade(body, 0.78)
    p = Pen()
    if r.random() < 0.5:
        # --- Seitenansicht
        flip = r.choice((-1, 1))
        def X(x): return 300 + flip * (x - 300)
        def poly(pts, f, l=None, w=5): p.poly([(X(x), y) for x, y in pts], f, l, w)
        def ell(cx, cy, rx, ry, f, l=None, w=5, a=0): p.ell(X(cx), cy, rx, ry, f, l, w, a * flip)
        by = 345 + jit(r, 10)
        for lx in (270, 330):
            p.line([(X(lx), by + 110), (X(lx), by + 170)], hx("8A5A2C"), 7)
            p.line([(X(lx - 22), by + 175), (X(lx + 22), by + 175)], hx("8A5A2C"), 7)
        poly([(150, by + 20), (30 + jit(r, 14), by - 55), (20, by + 55 + jit(r, 10))], wing, ol, 6)
        ell(285, by, 175 + jit(r, 10), 118 + jit(r, 8), body, ol, 7, a=-14)
        ell(300, by + 38, 112, 66, belly, None, 0, a=-14)
        ell(262, by - 4, 92, 52, wing, ol, 5, a=-20)
        hx_, hy = 420 + jit(r, 8), by - 108 + jit(r, 8)
        ell(hx_, hy, 88 + jit(r, 6), 88 + jit(r, 6), body, ol, 7)
        if r.random() < 0.55:
            for a in (-18, 0, 18):
                ell(hx_ - 12 + a * 0.9, hy - 100, 11, 34, wing, ol, 4, a=a - 10)
        poly([(hx_ + 70, hy - 20), (hx_ + 150, hy + 8), (hx_ + 70, hy + 32)], beak, ol, 5)
        ell(hx_ + 22, hy - 16, 22, 22, WHITE, ol, 4)
        ell(hx_ + 27, hy - 16, 12, 12, INK)
        ell(hx_ + 31, hy - 20, 4, 4, WHITE)
        tilt = r.uniform(-8, 8)
    else:
        # --- Frontalansicht
        cx, cy = 300 + jit(r, 8), 330 + jit(r, 8)
        R = 190 + jit(r, 14)
        for s in (-1, 1):
            p.line([(cx + s * 60, cy + R - 25), (cx + s * 60, cy + R + 40)], hx("8A5A2C"), 7)
            p.line([(cx + s * 60 - 22, cy + R + 44), (cx + s * 60 + 22, cy + R + 44)], hx("8A5A2C"), 7)
        for s in (-1, 1):
            p.ell(cx + s * (R - 8), cy + 40, 52, 120, wing, ol, 6, ang=s * -14)
        p.ell(cx, cy, R, R * 0.96, body, ol, 7)
        p.ell(cx, cy + 70, R * 0.62, R * 0.64, belly)
        if r.random() < 0.6:
            for a in (-26, 0, 26):
                p.ell(cx + a * 1.6, cy - R * 0.98, 15, 44, wing, ol, 5, ang=a)
        for s in (-1, 1):
            x, y = cx + s * 78, cy - 55
            p.ell(x, y, 40, 40, WHITE, ol, 5)
            p.ell(x - s * 3, y + 2, 20, 20, INK)
            p.ell(x - s * 3 + 6, y - 6, 6, 6, WHITE)
        p.poly([(cx - 38, cy + 8), (cx + 38, cy + 8), (cx, cy + 82)], beak, ol, 5)
        p.line([(cx - 30, cy + 34), (cx + 30, cy + 34)], ol, 3)
        tilt = r.uniform(-8, 8)
    return p.im, tilt

DRAW = {"cat": cat, "dog": dog, "bird": bird}

def make(cls, seed, size):
    r = random.Random(seed)
    layer, tilt = DRAW[cls](r)
    sc = r.uniform(0.92, 1.0) if cls == "bird" else r.uniform(1.0, 1.14)
    layer = layer.rotate(tilt, resample=Image.BICUBIC, center=(N / 2, N / 2))
    w = int(N * sc)
    layer = layer.resize((w, w), Image.LANCZOS)
    bg = r.choice(BGS)
    img = Image.new("RGB", (N, N), bg)
    ox = (N - w) // 2 + int(r.uniform(-0.05, 0.05) * N)
    oy = (N - w) // 2 + int(r.uniform(-0.05, 0.05) * N)
    img.paste(layer, (ox, oy), layer)
    return img.resize((size, size), Image.LANCZOS)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=160, help="Trainingsbilder je Klasse")
    ap.add_argument("--test", type=int, default=40, help="Testbilder je Klasse")
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="dataset")
    a = ap.parse_args()
    man = {"classes": list(DRAW), "train": {}, "test": {}}
    for split, n, base in (("train", a.train, 1_000_000), ("test", a.test, 9_000_000)):
        for ci, cls in enumerate(DRAW):
            d = os.path.join(a.out, split, cls)
            os.makedirs(d, exist_ok=True)
            names = []
            for i in range(n):
                name = f"{cls}_{i:04d}.png"
                make(cls, a.seed * 7919 + base + ci * 100_000 + i, a.size).save(os.path.join(d, name), optimize=True)
                names.append(name)
            man[split][cls] = names
            print(f"{split}/{cls}: {n} Bilder")
    json.dump(man, open(os.path.join(a.out, "manifest.json"), "w"), indent=1)

if __name__ == "__main__":
    main()
