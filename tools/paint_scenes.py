"""Paints the misty scenes used on the site. Run: python3 tools/paint_scenes.py

Needs numpy and pillow. Everything is drawn from code, so the art is original.
Each layer is a silhouette, blurred and paled by distance, with fog between.
"""
import math
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

OUT = Path(__file__).resolve().parent.parent / "images"
DARK, MID, LIGHT = (18, 24, 26), (112, 122, 122), (214, 217, 213)


def noise(w, h, seed, cells=(3, 6, 12, 24), stretch=2.5):
    """Soft cloud noise from 0 to 1, stretched sideways like drifting mist."""
    rng = np.random.default_rng(seed)
    total, amp, weight = np.zeros((h, w), np.float32), 1.0, 0.0
    for c in cells:
        gw = max(2, int(c * w / h / stretch) + 2)
        grid = Image.fromarray(rng.random((c + 2, gw)).astype(np.float32))
        total += amp * np.asarray(grid.resize((w, h), Image.BICUBIC))
        weight += amp
        amp *= 0.55
    total /= weight
    lo, hi = np.percentile(total, (2, 98))
    return np.clip((total - lo) / (hi - lo), 0, 1)


def conifer(d, x, base, height, rng, lean=0.0):
    """A spruce: a thin trunk with ragged, drooping branches."""
    top = base - height
    trunk = max(1.5, height * 0.011)
    d.polygon([(x + lean, top), (x - trunk, base), (x + trunk, base)], fill=255)
    levels = int(15 + height / 24)
    bare = rng.uniform(0.80, 0.92)
    for i in range(levels):
        t = (i + rng.uniform(-0.3, 0.3)) / levels
        if t < 0.015 or t > bare:
            continue
        y = top + t * height
        cx = x + lean * (1 - t)
        for side in (-1, 1):
            if rng.random() < 0.1:
                continue
            reach = height * (0.006 + 0.17 * t ** 0.9) * rng.uniform(0.45, 1.15)
            droop = reach * rng.uniform(0.25, 0.6)
            thick = height * 0.004 + reach * 0.1
            tip = (cx + side * reach, y + droop)
            d.polygon([(cx, y - thick), tip, (cx, y + thick * 1.6)], fill=255)
            for k in range(int(4 + reach / 7)):
                s = rng.uniform(0.15, 1)
                bx, by = cx + side * reach * s, y + droop * s
                hang = thick * rng.uniform(0.8, 2.4) * (1.15 - s * 0.6)
                d.polygon([(bx - thick * 0.35, by - thick * 0.2),
                           (bx + thick * 0.35, by - thick * 0.2),
                           (bx + side * thick * 0.4, by + hang)], fill=255)


def ridge(w, base, height, seed, rough=1.0):
    """Ground line as an array of y values."""
    rng = random.Random(seed)
    x = np.arange(w) / w
    y = np.zeros(w)
    for f, a in ((0.7, 1), (1.6, 0.5), (3.7, 0.2 * rough), (9, 0.06 * rough), (23, 0.02 * rough)):
        y += a * np.sin(2 * math.pi * (f * x + rng.random()))
    return base - height * (y + 1.2) / 2.4


class Scene:
    def __init__(self, w, h, sky_top, sky_low, seed):
        self.w, self.h, self.rng = w, h, random.Random(seed)
        ramp = np.linspace(0, 1, h, dtype=np.float32)[:, None]
        self.v = sky_top + (sky_low - sky_top) * ramp + 0.07 * (noise(w, h, seed) - 0.5)

    def layer(self, draw, tone, blur=0, fade=None):
        """Paint a silhouette. fade=(y0, y1) dissolves it into mist downward."""
        m = Image.new("L", (self.w, self.h), 0)
        draw(ImageDraw.Draw(m))
        if blur:
            m = m.filter(ImageFilter.GaussianBlur(blur))
        a = np.asarray(m, np.float32) / 255
        if fade:
            y = np.arange(self.h, dtype=np.float32)[:, None]
            a = a * (1 - np.clip((y - fade[0]) / (fade[1] - fade[0]), 0, 1) * 0.92)
        self.v = self.v * (1 - a) + tone * a

    def land(self, line, tone, blur, fade=None, trees=(), depth=1.0):
        def draw(d):
            d.polygon([(0, self.h), *enumerate(line.tolist()), (self.w, self.h)], fill=255)
            for x, size in trees:
                px = min(self.w - 1, max(0, int(x)))
                conifer(d, x, line[px] + size * 0.04, size, self.rng, self.rng.uniform(-4, 4) * depth)
        self.layer(draw, tone, blur, fade)

    def mist(self, y, spread, strength, seed, tone=0.93):
        """A bank of mist centred on height y."""
        yy = np.arange(self.h, dtype=np.float32)[:, None]
        band = np.exp(-(((yy - y) / spread) ** 2))
        a = np.clip(band * strength * (0.35 + 0.9 * noise(self.w, self.h, seed)), 0, 1)
        self.v = self.v * (1 - a) + tone * a

    def water(self, y0, seed):
        """Mirror everything above y0 into still, rippled water."""
        rows = self.h - y0
        src = np.clip(y0 - 1 - np.arange(rows) * 0.92, 0, y0 - 1).astype(int)
        mirror = Image.fromarray((np.clip(self.v[src], 0, 1) * 255).astype(np.uint8))
        mirror = np.asarray(mirror.filter(ImageFilter.GaussianBlur(3)), np.float32) / 255
        depth = np.linspace(0, 1, rows, dtype=np.float32)[:, None]
        ripple = noise(self.w, rows, seed, cells=(24, 60, 120), stretch=9) - 0.5
        shift = (ripple * (6 + 46 * depth)).astype(int)
        cols = np.clip(np.arange(self.w)[None] + shift, 0, self.w - 1)
        mirror = np.take_along_axis(mirror, cols, 1)
        self.v[y0:] = mirror * (0.95 - 0.27 * depth) + ripple * 0.07 * depth

    def colour(self):
        v = np.clip(self.v, 0, 1)
        # Fine dither keeps the long gradients from banding.
        v = v + np.random.default_rng(1).normal(0, 0.004, v.shape)
        rgb = [np.interp(v, (0, 0.5, 1), (a, b, c)) for a, b, c in zip(DARK, MID, LIGHT)]
        return np.stack(rgb, -1).astype(np.float32)


def glow(rgb, x, y, radius, colour=(255, 186, 92), strength=1.0, squash=1.0):
    h, w = rgb.shape[:2]
    yy, xx = np.ogrid[:h, :w]
    r = np.sqrt((xx - x) ** 2 + ((yy - y) / squash) ** 2) / radius
    a = (strength * np.exp(-r * 2.6))[..., None].astype(np.float32)
    rgb += (np.array(colour, np.float32) - rgb) * np.clip(a, 0, 1)


def save(rgb, name, quality=80):
    Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).save(OUT / name, quality=quality, method=6)
    print(name, (OUT / name).stat().st_size // 1024, "KB")


def trees(rng, spans, lo, hi):
    """spans: (from x, to x, count)"""
    return [(rng.uniform(a, b), rng.uniform(lo, hi)) for a, b, n in spans for _ in range(n)]


def boat(rgb, x, y, s):
    """A small rowboat with one figure and a lantern, plus its reflection."""
    w, h = rgb.shape[1], rgb.shape[0]
    k = 3
    box = (int(x - 1.6 * s), int(y - 1.2 * s), int(x + 1.6 * s), int(y + 1.2 * s))
    m = Image.new("L", ((box[2] - box[0]) * k, (box[3] - box[1]) * k), 0)
    d = ImageDraw.Draw(m)
    P = lambda pts: [((px * s + x - box[0]) * k, (py * s + y - box[1]) * k) for px, py in pts]
    hull = [(-1, -.20), (-.86, -.15), (-.5, -.10), (0, -.08), (.5, -.10), (.84, -.16), (1.02, -.24),
            (.9, -.06), (.7, .03), (.3, .06), (-.4, .06), (-.74, .02), (-.92, -.08)]
    body = [(-.36, -.08), (-.38, -.34), (-.33, -.50), (-.22, -.56), (-.11, -.50), (-.05, -.33), (.10, -.24),
            (.12, -.18), (-.04, -.2), (.02, -.08)]
    head = [(-.22 + .085 * math.cos(a), -.655 + .1 * math.sin(a)) for a in np.linspace(0, 6.28, 24)]
    pole = [(.80, -.14), (.79, -.62), (.66, -.68), (.665, -.70), (.82, -.65), (.835, -.14)]
    for shape in (hull, body, head, pole):
        d.polygon(P(shape), fill=255)
    m = m.resize((box[2] - box[0], box[3] - box[1]), Image.LANCZOS)
    a = np.asarray(m, np.float32) / 255
    mid = int(y + .05 * s) - box[1]
    n = min(mid, a.shape[0] - mid)
    ref = np.zeros_like(a)
    ref[mid:mid + n] = a[mid - n:mid][::-1] * np.linspace(.55, .1, n)[:, None]
    ref = np.asarray(Image.fromarray((ref * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(2.2)), np.float32) / 255
    region = rgb[box[1]:box[3], box[0]:box[2]]
    for alpha in (ref, a):
        region[:] = region * (1 - alpha[..., None]) + np.array((24, 30, 32), np.float32) * alpha[..., None]
    lx, ly = x + .66 * s, y - .60 * s
    glow(rgb, lx, ly, s * 1.9, strength=.42)
    glow(rgb, lx, ly, s * .2, (255, 226, 160), 1.6)
    glow(rgb, lx, y + .62 * s, s * .5, strength=.42, squash=2.6)


def lake():
    w, h, shore = 2400, 1500, 1010
    s, r = Scene(w, h, .80, .98, 11), random.Random(5)
    s.land(ridge(w, 800, 330, 2), .82, 7, (520, 860))
    s.land(ridge(w, 880, 280, 8), .73, 5, (620, 930), trees(r, [(0, w, 110)], 34, 70))
    s.mist(850, 120, .8, 21)
    right = ridge(w, 1010, 60, 4) - 330 * np.clip((np.arange(w) / w - .60) / .4, 0, 1) ** 1.25
    s.land(right, .56, 3.2, (760, 1030), trees(r, [(1500, 2400, 46)], 110, 215))
    s.mist(950, 90, .85, 22)
    left = 1035 - 300 * np.clip((.36 - np.arange(w) / w) / .36, 0, 1) ** 1.15
    s.land(left, .36, 1.8, (860, 1060), trees(r, [(-20, 640, 30)], 170, 340))
    s.mist(1000, 60, .75, 23)
    s.water(shore, 31)
    s.mist(shore + 8, 42, .7, 24)
    rgb = s.colour()
    boat(rgb, 1330, 1225, 74)
    save(rgb, "lake.webp")


def forest():
    w, h = 2400, 1500
    s, r = Scene(w, h, .97, .90, 41), random.Random(9)
    s.land(ridge(w, 1080, 90, 3), .83, 7, None, trees(r, [(0, w, 60)], 260, 520))
    s.mist(1000, 320, .75, 42)
    s.land(ridge(w, 1230, 70, 6), .66, 4, None, trees(r, [(0, 850, 15), (1600, w, 15)], 420, 760))
    s.mist(1150, 260, .8, 43)
    edge = np.abs(np.arange(w) / w - .5) * 2
    s.land(1440 - 170 * edge ** 2, .40, 2, None, trees(r, [(-60, 430, 7), (1990, 2460, 7)], 700, 1080))
    s.mist(1420, 170, .95, 44)
    s.mist(1560, 170, 2.2, 45, .955)
    s.mist(-60, 220, 2, 46, .955)
    save(s.colour(), "forest.webp")


def dusk():
    w, h, shore = 2400, 1300, 800
    s, r = Scene(w, h, .97, .52, 61), random.Random(14)
    s.land(ridge(w, 700, 230, 12), .46, 6, (520, 800))
    s.mist(690, 110, .6, 62, .66)
    s.land(ridge(w, 815, 90, 15), .24, 2.4, None, trees(r, [(0, w, 90)], 70, 190))
    s.mist(785, 40, .7, 63, .5)
    s.water(shore, 64)
    s.v[shore:] *= np.linspace(.9, .3, h - shore)[:, None]

    def reeds(d):
        for _ in range(330):
            x = r.choice((r.gauss(140, 230), r.gauss(2280, 210)))
            tall, bend = r.uniform(120, 420), r.uniform(-70, 70)
            pts = [(x + bend * t * t, h + 10 - tall * t) for t in np.linspace(0, 1, 9)]
            d.line(pts, fill=255, width=r.choice((2, 3, 4)))
            if r.random() < .2:
                tx, ty = pts[-2]
                d.ellipse((tx - 6, ty - 26, tx + 6, ty + 22), fill=255)
    s.layer(reeds, .02, .8)
    rgb = s.colour()
    glow(rgb, 1520, 742, 120, strength=.4)
    glow(rgb, 1520, 742, 14, (255, 226, 160), 1.8)
    glow(rgb, 1520, 880, 46, strength=.45, squash=3.6)
    save(rgb, "dusk.webp")


def banners():
    """Wide scenes for the top of the Projects and Interests pages."""
    w, h = 2400, 1000
    s, r = Scene(w, h, .74, .97, 101), random.Random(6)
    s.land(ridge(w, 560, 360, 21), .76, 6, (260, 640))
    s.land(ridge(w, 720, 340, 38), .62, 4, (400, 800), trees(r, [(0, w, 60)], 30, 70))
    s.mist(600, 110, .8, 102)
    s.land(ridge(w, 860, 260, 27), .40, 2, (640, 930), trees(r, [(0, 900, 24), (1500, w, 24)], 90, 200))
    s.mist(900, 130, .95, 103)
    s.mist(1060, 150, 2.4, 104, .955)
    save(s.colour(), "valley.webp")

    s, r = Scene(w, h, .58, .95, 111), random.Random(17)
    s.layer(lambda d: d.ellipse((1500, 170, 1730, 400), fill=255), .99, 2.5)
    s.mist(390, 80, .7, 112, .84)
    s.land(ridge(w, 660, 170, 44), .68, 5, (500, 720))
    s.mist(650, 90, .8, 113)
    s.land(ridge(w, 860, 130, 52), .34, 1.8, (760, 960), trees(r, [(0, 760, 24)], 90, 190) + trees(r, [(1800, w, 18)], 170, 360))
    s.mist(900, 110, .9, 114)
    s.mist(1060, 150, 2.4, 115, .955)
    save(s.colour(), "moonrise.webp")


def covers():
    """Three small scenes standing in for project pictures."""
    w, h = 1200, 900
    s, r = Scene(w, h, .72, .97, 71), random.Random(3)
    s.land(ridge(w, 720, 420, 21), .74, 5, (380, 760))
    s.land(ridge(w, 860, 420, 33), .50, 2.5, (520, 900), trees(r, [(0, w, 26)], 50, 120))
    s.mist(690, 110, .8, 72)
    s.land(ridge(w, 960, 230, 27), .16, 1, None, trees(r, [(0, 420, 9), (950, w, 5)], 150, 330))
    save(s.colour(), "cover-ridge.webp")

    s, r = Scene(w, h, .50, .95, 81), random.Random(8)
    s.layer(lambda d: d.ellipse((690, 130, 910, 350), fill=255), .99, 2.5)
    s.mist(330, 90, .7, 82, .82)
    s.land(ridge(w, 650, 160, 44), .66, 5, (480, 680))
    s.water(640, 83)
    s.mist(645, 40, .8, 84)
    s.land(np.linspace(720, 1010, w), .12, 1, None, trees(r, [(0, 330, 8)], 330, 610))
    save(s.colour(), "cover-moon.webp")

    s, r = Scene(w, h, .93, .84, 91), random.Random(21)
    s.land(ridge(w, 700, 60, 51), .74, 5, None, trees(r, [(0, w, 24)], 260, 480))
    s.mist(640, 170, .8, 92)
    s.land(ridge(w, 790, 60, 53), .20, 1.2, None, trees(r, [(0, 300, 6), (900, w, 6)], 380, 640))

    def cabin(d):
        d.polygon([(455, 790), (455, 610), (745, 610), (745, 790)], fill=255)
        d.polygon([(415, 625), (600, 470), (785, 625)], fill=255)
        d.rectangle((675, 480, 708, 570), fill=255)
    s.layer(cabin, .12, 1)
    s.mist(850, 80, .7, 93)
    rgb = s.colour()
    rgb[655:725, 565:637] = (246, 190, 110)
    rgb[655:725, 599:603] = rgb[688:692, 565:637] = (40, 40, 38)
    glow(rgb, 601, 690, 190, strength=.42)
    save(rgb, "cover-cabin.webp")


def grain():
    g = np.random.default_rng(4).normal(128, 46, (220, 220)).clip(0, 255).astype(np.uint8)
    a = np.full_like(g, 26)
    Image.merge("LA", (Image.fromarray(g), Image.fromarray(a))).save(OUT / "grain.png")


def drifting_mist():
    """A see-through strip of fog that slides slowly across the opening scene."""
    w, h = 1400, 260
    y, x = np.linspace(-1, 1, h)[:, None], np.linspace(-1, 1, w)[None]
    edge = np.clip(1 - y ** 2, 0, 1) ** 1.5 * np.clip((1 - np.abs(x)) * 4, 0, 1)
    a = (edge * noise(w, h, 7) ** 1.3 * 175).astype(np.uint8)
    rgba = np.dstack([np.full((h, w), c, np.uint8) for c in (212, 216, 212)] + [a])
    Image.fromarray(rgba).save(OUT / "mist.webp", quality=70, method=6)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    lake(), forest(), dusk(), banners(), covers(), grain(), drifting_mist()
