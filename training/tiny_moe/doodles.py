"""Doodles: a Quick, Draw! drawing as a short string of letters, and a 28x28 picture made from that string (SPEC 2).

Quick, Draw! simplified drawings are lists of strokes; each stroke is a list of x values and a list of y values, 0 to 255.
One letter is five units: level = round(v / 5), 0 to 51, written A to Z then a to z. A point is two letters, across then
down; a comma lifts the pen. Two equal points in a row become one.

    [[[0, 50, 100], [0, 0, 20]], [[255], [255]]]   ->   "AAKAUE,zz"

    python3 doodles.py FILE.ndjson [N]      # print N strings and draw the first as text
"""
import json

import numpy as np
from PIL import Image, ImageDraw

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"     # level 0 is A, level 51 is z
LEVEL = {c: i for i, c in enumerate(LETTERS)}
MIN_LENGTH, MAX_LENGTH = 8, 160


def to_string(drawing):
    """Strokes -> string."""
    strokes = []
    for xs, ys in drawing:
        points = []
        for x, y in zip(xs, ys):
            point = LETTERS[round(x / 5)] + LETTERS[round(y / 5)]
            if not points or points[-1] != point:
                points.append(point)
        strokes.append("".join(points))
    return ",".join(strokes)


def from_string(text):
    """String -> strokes of levels (0 to 51), as [[xs], [ys]] per stroke. Raises ValueError if it is not a doodle."""
    strokes = []
    for part in text.split(","):
        if not part or len(part) % 2:
            raise ValueError(f"not a doodle stroke: {part!r}")
        levels = [LEVEL[c] for c in part]                           # KeyError for anything but a letter
        strokes.append([levels[0::2], levels[1::2]])
    return strokes


def is_doodle(text):
    try:
        from_string(text)
        return True
    except (ValueError, KeyError):
        return False


def keep(record):
    """A Quick, Draw! record -> its string, or None: only drawings marked recognised, 8 to 160 characters."""
    if not record.get("recognized"):
        return None
    text = to_string(record["drawing"])
    return text if MIN_LENGTH <= len(text) <= MAX_LENGTH else None


def read_ndjson(path, limit=None):
    """Yield (key_id, string) for each kept drawing of one Quick, Draw! file, reading at most `limit` lines."""
    with open(path) as f:
        for n, line in enumerate(f):
            if limit is not None and n >= limit:
                break
            record = json.loads(line)
            text = keep(record)
            if text is not None:
                yield record["key_id"], text


SCALE = 4                                                           # draw 4 times bigger, then shrink: smooth edges


def picture(text, size=28, width=1.5):
    """A doodle string -> a size x size uint8 picture, bright strokes on black, the drawing centred.

    The judge is trained on these pictures and scores the model's drawings with the same function, so both look alike."""
    big = size * SCALE
    image = Image.new("L", (big, big), 0)
    pen = ImageDraw.Draw(image)
    strokes = from_string(text)
    xs = [x for s in strokes for x in s[0]]
    ys = [y for s in strokes for y in s[1]]
    margin = 2 * SCALE
    step = (big - 2 * margin) / 51                                  # one level in big pixels
    dx = (big - (max(xs) + min(xs)) * step) / 2                     # centre the drawing's box
    dy = (big - (max(ys) + min(ys)) * step) / 2
    w = round(width * SCALE)
    for sx, sy in strokes:
        points = [(dx + x * step, dy + y * step) for x, y in zip(sx, sy)]
        if len(points) > 1:
            pen.line(points, fill=255, width=w, joint="curve")
        for px, py in points[:1] + points[-1:]:                     # round the ends (and draw lone dots)
            pen.ellipse((px - w / 2, py - w / 2, px + w / 2, py + w / 2), fill=255)
    return np.asarray(image.resize((size, size), Image.Resampling.BOX), dtype=np.uint8)


def as_text(pixels):
    """A picture as rows of characters, for a quick look in a terminal."""
    shades = " .:-=+*#%@"
    return "\n".join("".join(shades[int(v) * 9 // 255] for v in row) for row in pixels)


if __name__ == "__main__":
    import sys
    path, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 5
    rows = list(read_ndjson(path, limit=10 * n))[:n]
    for key, text in rows:
        print(key, len(text), text)
    print(as_text(picture(rows[0][1])))
