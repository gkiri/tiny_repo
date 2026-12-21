"""render.py - the camera: a bench state in, a 96 x 96 RGB picture out (module 3, "Build the badge bench").

Two renderers that must give the same bytes:
  - render(state): the reference. Plain loops over sprite pixels, easy to read, about 100 frames a second.
  - render_batch(records): the same picture for a whole batch at once with numpy, for training: about 6,000
    frames a second on one core (batch 512; 5,400 at batch 160).
The TypeScript twin (engine/render.ts) follows render() line by line. tests/test_bench_render.py and the parity
test hold all three to the same bytes.

Everything is whole numbers. A sprite pixel has a colour and an alpha a in 0..255, and laying it on the picture is
    new = round_div(colour * a + old * (255 - a), 255)
the only blend there is. Sprites are alpha masks in sprites.json, read by both languages; the colours are in its
palette, so a badge's look is mixed here from three masks: its shape (alpha), its darker enamel rim, and a small
shine.

The layers, back to front:
  1. the bench (one flat colour: nothing in the background can carry information);
  2. the striped tray, then the dotted tray;
  3. the resting badges' shadows, 1 pixel down and right (a badge lying on the bench), then the resting badges in
     index order (an index says nothing about the target: kinds are shuffled and the order is drawn uniformly);
  4. a held badge: its shadow far below it (3 right, 4 down: it hangs in the air), then the badge on the magnet;
  5. the magnet: a brass ring around its centre. Off: dull brass with dark studs. On: bright brass with four red
     studs lit;
  6. the countdown lamp of the release experiment (SPEC section 8), when the state has one: a dark strip in the
     top-left corner, pixels (0..12, 0..4), with three pips; `lamp` of them are lit, left to right. It is drawn
     last and may cover the corner of a badge near (9, 9); release scenes should leave that corner free.

`python -m training.tiny_vla.render --make-sprites` rebuilds sprites.json from the drawings in make_sprites()
(analytic shapes, 4 x 4 samples a pixel); the result is stored, so nothing here depends on floating point.
"""
import json
from pathlib import Path
import sys

import numpy as np

from .bench import (BX, BY, HELD, K, LAMP, MX, MY, ON, SIZE, TX, TY, TRAY_LEFT, TRAY_UP, BADGE_HALF, round_div,
                    to_record)

SPRITES = Path(__file__).resolve().parent / "sprites.json"


# --- the sprites, built once from sprites.json --------------------------------------------------------------------------

def mix(p, q, w):
    """Colour p moved towards colour q by w/255, per channel."""
    return tuple(round_div(a * (255 - w) + b * w, 255) for a, b in zip(p, q))


def load_sprites(path=SPRITES):
    """Read sprites.json and mix every sprite the camera draws, as rows of (r, g, b, a) pixels."""
    d = json.loads(Path(path).read_text())
    pal = d["palette"]
    n = d["badge"]

    def grid(values, w):
        return [values[r * w:(r + 1) * w] for r in range(len(values) // w)]

    badges = []           # 24 kinds: colour-major, as bench.kind()
    for colour in pal["badges"]:
        for shape in d["shape_order"]:
            m = d["shapes"][shape]
            px = []
            for a, rim, shine in zip(m["alpha"], m["rim"], m["shine"]):
                c = mix(mix(colour["body"], colour["rim"], rim), pal["shine"], shine)
                px.append(c + (a,))
            badges.append(grid(px, n))
    shadows = []          # 4 shapes
    for shape in d["shape_order"]:
        a = d["shapes"][shape]["alpha"]
        shadows.append(grid([tuple(pal["shadow"]) + (round_div(v * pal["shadow_strength"], 255),) for v in a], n))
    t = d["tray"]
    trays = []            # striped, dotted
    for name, colours in zip(("striped", "dotted"), pal["trays"]):
        px = []
        for a, border, pattern in zip(t["alpha"], t["border"], t[name]):
            c = mix(mix(colours["base"], colours["pattern"], pattern), colours["border"], border)
            px.append(c + (a,))
        trays.append(grid(px, t["w"]))
    g = d["magnet"]
    magnets = []          # off, on
    for colours in (pal["magnet_off"], pal["magnet_on"]):
        px = []
        for a, edge, stud in zip(g["alpha"], g["edge"], g["studs"]):
            c = mix(mix(colours["body"], colours["edge"], edge), colours["studs"], stud)
            px.append(c + (a,))
        magnets.append(grid(px, g["size"]))
    return dict(badges=badges, shadows=shadows, trays=trays, magnets=magnets, bench=tuple(pal["bench"]),
                lamp=d["lamp"], lamp_colours=pal["lamp"], rest=tuple(d["rest"]), lift=tuple(d["lift"]),
                magnet_half=g["size"] // 2)


SPRITE = load_sprites() if SPRITES.exists() else None


# --- the reference renderer ------------------------------------------------------------------------------------------------

def paint(img, sprite, x0, y0):
    """Lay an RGBA sprite on the picture with its top-left pixel at (x0, y0); pixels off the picture are skipped."""
    for r, row in enumerate(sprite):
        y = y0 + r
        if not 0 <= y < SIZE:
            continue
        for c, (red, green, blue, a) in enumerate(row):
            x = x0 + c
            if a == 0 or not 0 <= x < SIZE:
                continue
            old = img[y][x]
            img[y][x] = (round_div(red * a + old[0] * (255 - a), 255),
                         round_div(green * a + old[1] * (255 - a), 255),
                         round_div(blue * a + old[2] * (255 - a), 255))


def fill(img, x0, y0, w, h, colour):
    for y in range(y0, y0 + h):
        for x in range(x0, x0 + w):
            img[y][x] = tuple(colour)


def draw_lamp(img, lit):
    lamp, colours = SPRITE["lamp"], SPRITE["lamp_colours"]
    fill(img, lamp["x"], lamp["y"], lamp["w"], lamp["h"], colours["housing"])
    for i, (px, py) in enumerate(lamp["pips"]):
        fill(img, px, py, lamp["pip"], lamp["pip"], colours["lit"] if i < lit else colours["dark"])


def render(s):
    """The camera's picture of state s: a uint8 array [96, 96, 3]."""
    sp = SPRITE
    img = [[sp["bench"]] * SIZE for _ in range(SIZE)]
    for j, (tx, ty) in enumerate(s.trays):
        paint(img, sp["trays"][j], tx - TRAY_LEFT, ty - TRAY_UP)
    resting = [k for k in range(4) if k != s.held]
    for k in resting:
        bx, by = s.badges[k]
        paint(img, sp["shadows"][s.kinds[k] % 4], bx - BADGE_HALF + sp["rest"][0], by - BADGE_HALF + sp["rest"][1])
    for k in resting:
        bx, by = s.badges[k]
        paint(img, sp["badges"][s.kinds[k]], bx - BADGE_HALF, by - BADGE_HALF)
    if s.held >= 0:
        bx, by = s.badges[s.held]
        kind = s.kinds[s.held]
        paint(img, sp["shadows"][kind % 4], bx - BADGE_HALF + sp["lift"][0], by - BADGE_HALF + sp["lift"][1])
        paint(img, sp["badges"][kind], bx - BADGE_HALF, by - BADGE_HALF)
    half = sp["magnet_half"]
    paint(img, sp["magnets"][s.on], s.magnet[0] - half, s.magnet[1] - half)
    if s.lamp >= 0:
        draw_lamp(img, s.lamp)
    return np.array(img, dtype=np.uint8)


# --- the batch renderer ------------------------------------------------------------------------------------------------------
#
# The same layers and the same blend as render(), for a whole batch with numpy. Its tricks change no byte
# (tests/test_bench_render.py compares the two on thousands of states):
#   - one canvas 12 pixels wider each side, so no sprite needs clipping; it is cropped at the end;
#   - a pixel is one 32-bit word (red | green << 8 | blue << 16), so reading and writing a sprite's pixels in every
#     frame is one gather and one scatter of whole words;
#   - only a sprite's visible pixels are touched (alpha 0 leaves a pixel as it was), and badges are drawn one shape
#     at a time so frames that share a shape share the list of pixels;
#   - round_div(n, 255) for 0 <= n <= 65025 equals (n + 127) // 255 (255 is odd, so n / 255 is never exactly a
#     half), and y // 255 equals (y + 1 + (y >> 8)) >> 8 for every y up to 65152.

MARGIN = 12
CANVAS = SIZE + 2 * MARGIN

_TABLES = None


def _pack(rgb):
    rgb = np.asarray(rgb, dtype=np.uint32)
    return rgb[..., 0] | (rgb[..., 1] << 8) | (rgb[..., 2] << 16)


def _visible(alpha):
    """The flat offsets (on the canvas) and the indices (in the sprite) of the pixels whose alpha is not 0."""
    h, w = alpha.shape
    r, c = np.nonzero(alpha)
    return (r * CANVAS + c).astype(np.int64), (r * w + c).astype(np.int64)


def _layer(offs, rgb, alpha):
    """A sprite's visible pixels, split: opaque ones (alpha 255) are simply written, the others blended."""
    solid = alpha == 255
    return dict(solid_offs=offs[solid], solid=_pack(rgb[..., solid, :]),
                offs=offs[~solid], rgb=rgb[..., ~solid, :], alpha=alpha[~solid])


def _tables():
    global _TABLES
    if _TABLES is None:
        sp = SPRITE
        badges = np.array(sp["badges"], dtype=np.uint32)          # [24, 15, 15, 4]
        shadows = np.array(sp["shadows"], dtype=np.uint32)        # [4, 15, 15, 4]
        n = badges.shape[1] * badges.shape[2]
        shapes = []
        for s in range(4):
            offs, pix = _visible(shadows[s, :, :, 3])               # a shape's shadow and its badges share the mask
            shapes.append(dict(badge=_layer(offs, badges[s::4].reshape(6, n, 4)[:, pix, :3], badges[s, :, :, 3].reshape(n)[pix]),
                               shadow=_layer(offs, shadows[s].reshape(n, 4)[pix, :3], shadows[s].reshape(n, 4)[pix, 3])))

        def shared(sprite):
            sprite = np.array(sprite, dtype=np.uint32)
            offs, pix = _visible(sprite[:, :, 3])
            flat = sprite.reshape(-1, 4)[pix]
            return _layer(offs, flat[:, :3], flat[:, 3])
        bench = np.full(CANVAS * CANVAS, _pack(sp["bench"]), dtype=np.uint32)
        _TABLES = dict(shapes=shapes, trays=[shared(t) for t in sp["trays"]],
                       magnets=[shared(m) for m in sp["magnets"]], bench=bench)
    return _TABLES


def _paint_batch(canvas, frames, x0, y0, layer, colour=None):
    """paint() for many frames at once: one sprite layer (see _layer) laid on frame frames[i] with its top-left corner
    at (x0[i], y0[i]). colour picks per-frame colours from a layer that holds several (the badges' six colours)."""
    if len(frames) == 0:
        return
    base = frames.astype(np.int64) * (CANVAS * CANVAS) + (y0 + MARGIN) * CANVAS + (x0 + MARGIN)
    solid, rgb = layer["solid"], layer["rgb"]
    if colour is not None:
        solid, rgb = solid[colour], rgb[colour]
    if len(layer["solid_offs"]):
        canvas[base[:, None] + layer["solid_offs"][None, :]] = solid
    if len(layer["offs"]) == 0:
        return
    idx = base[:, None] + layer["offs"][None, :]
    old = canvas[idx]                                                         # [k, P] packed words
    a = layer["alpha"]
    keep = 255 - a
    out = np.zeros(old.shape, dtype=np.uint32)
    for ch in range(3):
        y = rgb[..., ch] * a + ((old >> (8 * ch)) & 255) * keep + 127
        out |= ((y + 1 + (y >> 8)) >> 8) << (8 * ch)
    canvas[idx] = out


def _paint_badges(canvas, t, frames, kinds, x0, y0, shadow):
    """Badges (or their shadows) for these frames, one shape at a time."""
    for s in range(4):
        g = np.nonzero(kinds % 4 == s)[0]
        if len(g) == 0:
            continue
        sh = t["shapes"][s]
        if shadow:
            _paint_batch(canvas, frames[g], x0[g], y0[g], sh["shadow"])
        else:
            _paint_batch(canvas, frames[g], x0[g], y0[g], sh["badge"], colour=kinds[g] // 4)


def render_batch(records):
    """render() for a batch of compact states (bench.RECORD numbers each): uint8 [n, 96, 96, 3]."""
    t, sp = _tables(), SPRITE
    rec = np.asarray(records, dtype=np.int64).reshape(-1, 21)
    n = len(rec)
    canvas = np.tile(t["bench"], n)
    every = np.arange(n)
    for j in range(2):
        _paint_batch(canvas, every, rec[:, TX + j] - TRAY_LEFT, rec[:, TY + j] - TRAY_UP, t["trays"][j])
    rest_x, rest_y = sp["rest"]
    for shadow in (True, False):
        for k in range(4):
            f = np.nonzero(rec[:, HELD] != k)[0]
            dx, dy = (rest_x, rest_y) if shadow else (0, 0)
            _paint_badges(canvas, t, f, rec[f, K + k], rec[f, BX + k] - BADGE_HALF + dx,
                          rec[f, BY + k] - BADGE_HALF + dy, shadow)
    f = np.nonzero(rec[:, HELD] >= 0)[0]
    if len(f):
        h = rec[f, HELD]
        kinds, bx, by = rec[f, K + h], rec[f, BX + h], rec[f, BY + h]
        lift_x, lift_y = sp["lift"]
        _paint_badges(canvas, t, f, kinds, bx - BADGE_HALF + lift_x, by - BADGE_HALF + lift_y, True)
        _paint_badges(canvas, t, f, kinds, bx - BADGE_HALF, by - BADGE_HALF, False)
    half = sp["magnet_half"]
    for on in (0, 1):
        f = np.nonzero(rec[:, ON] == on)[0]
        _paint_batch(canvas, f, rec[f, MX] - half, rec[f, MY] - half, t["magnets"][on])
    if sys.byteorder == "little":   # a packed word's bytes are then red, green, blue, 0
        img = canvas.view(np.uint8).reshape(n, CANVAS, CANVAS, 4)[:, MARGIN:MARGIN + SIZE, MARGIN:MARGIN + SIZE, :3].copy()
    else:
        words = canvas.reshape(n, CANVAS, CANVAS)[:, MARGIN:MARGIN + SIZE, MARGIN:MARGIN + SIZE]
        img = np.stack([(words >> (8 * ch)) & 255 for ch in range(3)], axis=-1).astype(np.uint8)
    f = np.nonzero(rec[:, LAMP] >= 0)[0]
    if len(f):
        lamp, colours = sp["lamp"], sp["lamp_colours"]
        img[f, lamp["y"]:lamp["y"] + lamp["h"], lamp["x"]:lamp["x"] + lamp["w"]] = colours["housing"]
        for i, (px, py) in enumerate(lamp["pips"]):
            lit = rec[f, LAMP] > i
            img[f, py:py + lamp["pip"], px:px + lamp["pip"]] = np.where(
                lit[:, None, None, None], np.array(colours["lit"], np.uint8), np.array(colours["dark"], np.uint8))
    return img


def render_states(states):
    """render_batch() for a list of bench.State."""
    return render_batch(np.array([to_record(s) for s in states], dtype=np.int32))


# --- how sprites.json was made (run once; the stored numbers are what both renderers read) -------------------------------

PALETTE = {
    "bench": [240, 236, 227],
    "badges": [   # bench.COLOURS order: body, then the darker enamel rim
        {"name": "coral", "body": [244, 113, 92], "rim": [176, 56, 44]},
        {"name": "cobalt", "body": [46, 94, 214], "rim": [18, 42, 126]},
        {"name": "gold", "body": [242, 188, 40], "rim": [150, 104, 8]},
        {"name": "mint", "body": [96, 210, 170], "rim": [28, 124, 94]},
        {"name": "plum", "body": [150, 64, 150], "rim": [80, 26, 82]},
        {"name": "ink", "body": [46, 50, 66], "rim": [12, 13, 22]},
    ],
    "shine": [255, 255, 255],
    "shadow": [58, 44, 32], "shadow_strength": 120,
    "trays": [
        {"name": "striped", "base": [206, 214, 226], "pattern": [128, 142, 170], "border": [88, 100, 128]},
        {"name": "dotted", "base": [230, 218, 198], "pattern": [156, 124, 86], "border": [126, 98, 64]},
    ],
    "magnet_off": {"body": [178, 154, 110], "edge": [92, 74, 46], "studs": [112, 94, 64]},
    "magnet_on": {"body": [238, 188, 76], "edge": [120, 82, 26], "studs": [228, 44, 34]},
    "lamp": {"housing": [54, 54, 60], "lit": [255, 178, 46], "dark": [104, 104, 112]},
}


def make_sprites():
    """Draw every mask analytically (signed distances, 4 x 4 samples a pixel) and return sprites.json's content."""
    ss = 4

    def samples(w, h):
        o = (np.arange(ss) + 0.5) / ss
        ys = (np.arange(h)[:, None] + o[None, :]).reshape(-1)
        xs = (np.arange(w)[:, None] + o[None, :]).reshape(-1)
        y, x = np.meshgrid(ys, xs, indexing="ij")
        return x, y

    def per_pixel(mask, w, h):
        """Fraction of each pixel's samples where mask holds, [h, w]."""
        return mask.reshape(h, ss, w, ss).mean(axis=(1, 3))

    def polygon_sd(x, y, pts):
        d = np.full(x.shape, np.inf)
        inside = np.zeros(x.shape, dtype=bool)
        for (x1, y1), (x2, y2) in zip(pts, pts[1:] + pts[:1]):
            ex, ey = x2 - x1, y2 - y1
            t = np.clip(((x - x1) * ex + (y - y1) * ey) / (ex * ex + ey * ey), 0, 1)
            d = np.minimum(d, np.hypot(x - x1 - t * ex, y - y1 - t * ey))
            crosses = ((y1 > y) != (y2 > y)) & (x < x1 + (y - y1) * ex / (ey if ey else 1e-12))
            inside ^= crosses
        return np.where(inside, -d, d)

    def box_sd(x, y, cx, cy, hx, hy, r):
        qx, qy = np.abs(x - cx) - (hx - r), np.abs(y - cy) - (hy - r)
        return np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - r

    def to255(v):
        return [int(round(255 * float(a))) for a in np.asarray(v).reshape(-1)]

    n = 15
    x, y = samples(n, n)
    star = []
    for i in range(10):
        ang = -np.pi / 2 + i * np.pi / 5
        rad = 7.8 if i % 2 == 0 else 3.7
        star.append((7.5 + rad * np.cos(ang), 8.1 + rad * np.sin(ang)))
    shape_sd = {
        "star": polygon_sd(x, y, star),
        "disc": np.hypot(x - 7.5, y - 7.5) - 7.0,
        "square": box_sd(x, y, 7.5, 7.5, 6.3, 6.3, 1.6),
        "triangle": polygon_sd(x, y, [(7.5, 0.4), (14.6, 13.6), (0.4, 13.6)]),
    }
    rim_width = {"star": 1.1, "disc": 1.6, "square": 1.6, "triangle": 1.4}   # thin arms keep a thinner rim
    shine_spot = ((x - 5.3) / 2.5) ** 2 + ((y - 5.0) / 1.7) ** 2 <= 1.0
    shapes = {}
    for name, sd in shape_sd.items():
        inside = per_pixel(sd <= 0, n, n)
        rim = per_pixel((sd <= 0) & (sd > -rim_width[name]), n, n)
        shine = per_pixel((sd <= -rim_width[name]) & shine_spot, n, n)
        safe = np.where(inside > 0, inside, 1)
        shapes[name] = {"alpha": to255(inside), "rim": to255(np.where(inside > 0, rim / safe, 0)),
                        "shine": to255(np.where(inside > 0, 0.5 * shine / safe, 0))}

    tw, th = 28, 24
    x, y = samples(tw, th)
    sd = box_sd(x, y, 14, 12, 14, 12, 3.2)
    inside = per_pixel(sd <= 0, tw, th)
    safe = np.where(inside > 0, inside, 1)
    border = per_pixel((sd <= 0) & (sd > -2.0), tw, th)
    floor = sd <= -2.0
    stripes = floor & (np.mod(x - y, 6.0) < 2.4)
    dots = np.zeros(x.shape, dtype=bool)
    for cx in (4, 9, 14, 19, 24):
        for cy in (4.5, 9.5, 14.5, 19.5):
            dots |= np.hypot(x - cx, y - cy) <= 1.45
    tray = {"w": tw, "h": th, "alpha": to255(inside), "border": to255(np.where(inside > 0, border / safe, 0)),
            "striped": to255(np.where(inside > 0, per_pixel(stripes, tw, th) / safe, 0)),
            "dotted": to255(np.where(inside > 0, per_pixel(floor & dots, tw, th) / safe, 0))}

    m = 21
    x, y = samples(m, m)
    r = np.hypot(x - 10.5, y - 10.5)
    ring = (r >= 7.8) & (r <= 10.3)
    edge = ring & ((r < 8.6) | (r > 9.5))
    studs = np.zeros(x.shape, dtype=bool)
    for k in range(4):
        ang = np.pi / 4 + k * np.pi / 2
        studs |= np.hypot(x - 10.5 - 9.05 * np.cos(ang), y - 10.5 - 9.05 * np.sin(ang)) <= 1.5
    inside = per_pixel(ring | studs, m, m)
    safe = np.where(inside > 0, inside, 1)
    magnet = {"size": m, "alpha": to255(inside), "edge": to255(np.where(inside > 0, per_pixel(edge & ~studs, m, m) / safe, 0)),
              "studs": to255(np.where(inside > 0, per_pixel(studs, m, m) / safe, 0))}

    return {
        "about": "Tiny VLA badge bench sprites: alpha masks (0..255) and the palette; made by render.make_sprites(), "
                 "read by render.py and src/specimen/tiny-vla/engine/render.ts.",
        "badge": n, "shape_order": ["star", "disc", "square", "triangle"], "shapes": shapes, "tray": tray,
        "magnet": magnet, "palette": PALETTE, "rest": [1, 1], "lift": [3, 4],
        "lamp": {"x": 0, "y": 0, "w": 13, "h": 5, "pip": 3, "pips": [[1, 1], [5, 1], [9, 1]]},
    }


def write_sprites(path=SPRITES):
    d = make_sprites()
    lines = ["{"]
    items = list(d.items())
    for i, (k, v) in enumerate(items):
        lines.append(f"  {json.dumps(k)}: {json.dumps(v, separators=(',', ':'))}" + ("," if i < len(items) - 1 else ""))
    lines.append("}")
    Path(path).write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    import sys
    if "--make-sprites" in sys.argv:
        write_sprites()
        print(f"wrote {SPRITES}")
