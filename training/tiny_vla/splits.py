"""splits.py - what training may see, and the exam it never sees (module 4, "Lock away the exam").

The exam is written and hashed before a single training example exists (SPEC section 4), so nothing learned from
the data can shape it. Three things are held out of training entirely:
  - four badge kinds: cobalt star, gold disc, mint square and plum triangle. Training never shows them, not even as
    a neighbour of the target. That leaves 36 of the 90 colour-shape pairs a scene can use;
  - a corner of the bench: x >= 60 and y <= 35. In training no badge centre, tray pixel or magnet start lies there,
    and no badge is ever carried through it;
  - three sentence templates (words.py).

Every random draw comes from one integer generator, sfc32, which the TypeScript twin (engine/rng.ts) repeats
exactly. Each item has its own stream: item i of a split is drawn from sfc32 seeded by (split key, i), so any item
can be rebuilt alone, in any order, in either language.

Balance (SPEC section 4). The order (which of the 4 badges, which of the 2 trays) is drawn after the layout and
independently of it, so all 8 orders are equally likely given any layout: no position, kind, index or drawing
order can predict the target without the words. Every layout rule is the same for all four badges (sample_layout
checks the carry paths of all 8 orders, and the magnet starts at least 17 from every badge) for the same reason.
Checks 2 and 3 fix the target by definition: the one unseen kind (check 2), or the one badge in the unseen corner
(check 3). Their layouts hold exactly one odd badge, and each item carries a control order naming another badge,
to report how often a policy goes for the odd one anyway.

Run `python -m training.tiny_vla.splits --write-exam` once, before any data: it writes exam/exam.json and its hash.
"""
import hashlib
import json
from pathlib import Path

from .bench import (COLOURS, SHAPES, LO, HI, Episode, Jump, Layout, Order, apart, badge_rect, carry_path, inside,
                    kind, overlaps, sample_layout, tray_rect)
from .words import BLANK, HELD_OUT_TEMPLATES, TRAIN_TEMPLATES

HERE = Path(__file__).resolve().parent
EXAM_DIR = HERE / "exam"

# --- the generator: sfc32, one stream per item ---------------------------------------------------------------------------

M32 = 0xFFFFFFFF


def hash32(x):
    """A 32-bit integer hash (lowbias32): turns neighbouring seeds into unrelated starting states."""
    x &= M32
    x ^= x >> 16
    x = (x * 0x7FEB352D) & M32
    x ^= x >> 15
    x = (x * 0x846CA68B) & M32
    return x ^ (x >> 16)


class Sfc32:
    """Chris Doty-Humphrey's small fast counting generator: four 32-bit words, add, shift, rotate.

    Small enough to write out in both languages and check that they agree draw for draw.
    """

    def __init__(self, a, b, c, d=1):
        self.a, self.b, self.c, self.d = a & M32, b & M32, c & M32, d & M32
        for _ in range(12):
            self.next()

    def next(self):
        """The next 32-bit number."""
        t = (self.a + self.b + self.d) & M32
        self.d = (self.d + 1) & M32
        self.a = self.b ^ (self.b >> 9)
        self.b = (self.c + (self.c << 3)) & M32
        c = ((self.c << 21) | (self.c >> 11)) & M32
        self.c = (c + t) & M32
        return t

    def below(self, n):
        """A whole number in [0, n), exactly uniform: draws that would favour small numbers are thrown away."""
        limit = (1 << 32) - (1 << 32) % n
        while True:
            x = self.next()
            if x < limit:
                return x % n


STREAMS = {
    "train-demo": 1, "train-point": 2,
    "val-demo": 11, "val-point": 12, "val-1": 21, "val-5": 25, "val-6": 26,
    "exam-1": 101, "exam-2": 102, "exam-3": 103, "exam-4": 104, "exam-5": 105, "exam-6": 106, "exam-blank": 107,
    "parity": 900, "lab": 1000,
}


def stream(name, index):
    """The generator for item `index` of the split called `name`."""
    a = hash32(STREAMS[name] ^ 0xA511E9B3)
    b = hash32(index ^ 0x63D83595)
    return Sfc32(a, b, hash32(a ^ b))


# --- what is held out ----------------------------------------------------------------------------------------------------

def _kind(colour, shape):
    return kind(COLOURS.index(colour), SHAPES.index(shape))


HELD_OUT_KINDS = frozenset({_kind("cobalt", "star"), _kind("gold", "disc"), _kind("mint", "square"),
                            _kind("plum", "triangle")})
REGION = (60, 0, 95, 35)   # x >= 60 and y <= 35, as an inclusive rectangle (x0, y0, x1, y1)

ALL_PAIRS = tuple((c1, c2, s1, s2) for c1 in range(len(COLOURS)) for c2 in range(c1 + 1, len(COLOURS))
                  for s1 in range(len(SHAPES)) for s2 in range(s1 + 1, len(SHAPES)))


def held_out_count(pair):
    c1, c2, s1, s2 = pair
    return sum(kind(c, s) in HELD_OUT_KINDS for c in (c1, c2) for s in (s1, s2))


TRAIN_PAIRS = tuple(p for p in ALL_PAIRS if held_out_count(p) == 0)   # 36 of 90
ODD_PAIRS = tuple(p for p in ALL_PAIRS if held_out_count(p) == 1)     # 48 of 90: exam check 2


def familiar_layout(rng, pairs=TRAIN_PAIRS):
    """A scene from the training distribution: training kinds, nothing in the held-out corner."""
    return sample_layout(rng, pairs, keep_out=REGION)


def train_order(rng, templates=TRAIN_TEMPLATES):
    """One of the 8 orders, uniformly, in one of the templates."""
    badge = rng.below(4)
    tray = rng.below(2)
    return Order(badge, tray, templates[rng.below(len(templates))])


# --- exam check 6: where a badge may jump to --------------------------------------------------------------------------------

JUMP_MIN, JUMP_MAX = 16, 30


def jump_spots(layout, k, first_only=False):
    """Every spot badge k could jump to: 16 to 30 units away (straight-line distance), on the reachable bench,
    clear of the other badges and the trays as at the start, outside the held-out corner, and with straight carry
    paths to both trays that stay out of it too (the familiar rules)."""
    bx, by = layout.badges[k]
    others = [b for j, b in enumerate(layout.badges) if j != k]
    spots = []
    for y in range(max(LO, by - JUMP_MAX), min(HI, by + JUMP_MAX) + 1):
        for x in range(max(LO, bx - JUMP_MAX), min(HI, bx + JUMP_MAX) + 1):
            d2 = (x - bx) ** 2 + (y - by) ** 2
            p = (x, y)
            if not JUMP_MIN ** 2 <= d2 <= JUMP_MAX ** 2 or inside(p, REGION):
                continue
            if not all(apart(p, o) for o in others):
                continue
            if any(overlaps(badge_rect(p, 1), tray_rect(t)) for t in layout.trays):
                continue
            if any(inside(q, REGION) for t in layout.trays for q in carry_path(x, y, t[0], t[1])):
                continue
            spots.append(p)
            if first_only:
                return spots
    return spots


# --- the exam (and the validation layouts, which use the same recipe on their own streams) ------------------------------

EXAM_CHECKS = ("1", "2", "3", "4", "5", "6", "blank")
EXAM_SIZE = 200
VAL_CHECKS = ("1", "5", "6")


def _other_badge(rng, layout, k):
    """A badge other than k, uniformly: the control order of checks 2 and 3."""
    others = [j for j in range(4) if j != k]
    return others[rng.below(3)]


def make_episode(check, index, split="exam"):
    """Item `index` of a check. Checks: 1 familiar, 2 unseen kind, 3 unseen corner, 4 unseen sentence, 5 one word
    swapped (two orders, both must succeed), 6 the target jumps mid-approach, blank: no words at all."""
    rng = stream(f"{split}-{check}", index)
    if check == "2":
        layout = familiar_layout(rng, ODD_PAIRS)
        odd = next(j for j in range(4) if layout.kinds[j] in HELD_OUT_KINDS)
        order = Order(odd, rng.below(2), TRAIN_TEMPLATES[rng.below(3)])
        control = Order(_other_badge(rng, layout, odd), rng.below(2), TRAIN_TEMPLATES[rng.below(3)])
        return Episode(layout, (order,), odd=odd, control=control, check=check, index=index)
    if check == "3":
        odd = rng.below(4)
        layout = sample_layout(rng, TRAIN_PAIRS, keep_out=REGION, inside_badge=odd)
        order = Order(odd, rng.below(2), TRAIN_TEMPLATES[rng.below(3)])
        control = Order(_other_badge(rng, layout, odd), rng.below(2), TRAIN_TEMPLATES[rng.below(3)])
        return Episode(layout, (order,), odd=odd, control=control, check=check, index=index)
    if check == "6":
        while True:   # every badge must have somewhere to jump to, so the target choice stays uniform
            layout = familiar_layout(rng)
            if all(jump_spots(layout, k, first_only=True) for k in range(4)):
                break
        order = train_order(rng)
        spots = jump_spots(layout, order.badge)
        return Episode(layout, (order,), event=Jump(spots[rng.below(len(spots))]), check=check, index=index)
    layout = familiar_layout(rng)
    if check == "1":
        return Episode(layout, (train_order(rng),), check=check, index=index)
    if check == "4":
        return Episode(layout, (train_order(rng, HELD_OUT_TEMPLATES),), check=check, index=index)
    if check == "blank":
        return Episode(layout, (Order(rng.below(4), rng.below(2), BLANK),), check=check, index=index)
    if check == "5":
        a = train_order(rng)
        word = rng.below(3)                       # 0: the colour, 1: the shape, 2: the tray
        k = layout.kinds[a.badge]
        if word == 2:
            b = Order(a.badge, 1 - a.tray, a.template)
        else:
            same = (lambda j: layout.kinds[j] % 4 == k % 4) if word == 0 else (lambda j: layout.kinds[j] // 4 == k // 4)
            other = next(j for j in range(4) if j != a.badge and same(j))
            b = Order(other, a.tray, a.template)
        return Episode(layout, (a, b), check=check, index=index)
    raise ValueError(f"no check {check!r}")


def episode_to_json(e):
    lay = e.layout
    out = {"kinds": list(lay.kinds), "badges": [list(b) for b in lay.badges], "trays": [list(t) for t in lay.trays],
           "magnet": list(lay.magnet), "orders": [[o.badge, o.tray, o.template] for o in e.orders]}
    if e.event is not None:
        out["jump"] = list(e.event.to)
    if e.odd >= 0:
        out["odd"] = e.odd
        out["control"] = [e.control.badge, e.control.tray, e.control.template]
    return out


def episode_from_json(d, check="", index=0):
    lay = Layout(tuple(d["kinds"]), tuple(tuple(b) for b in d["badges"]), tuple(tuple(t) for t in d["trays"]),
                 tuple(d["magnet"]))
    orders = tuple(Order(*o) for o in d["orders"])
    event = Jump(tuple(d["jump"])) if "jump" in d else None
    control = Order(*d["control"]) if "control" in d else None
    return Episode(lay, orders, event, d.get("odd", -1), control, check, index)


def exam_text():
    """The exam as text: one JSON object per line, a header line first. Its sha256 is the exam's fingerprint."""
    lines = [json.dumps({"exam": "tiny-vla", "version": 1, "checks": list(EXAM_CHECKS), "size": EXAM_SIZE,
                         "fields": "kinds = colour*4+shape; badges, trays (striped, dotted), magnet = [x, y]; "
                                   "orders = [badge, tray, template]; jump = check 6's destination; "
                                   "odd/control = checks 2 and 3"}, sort_keys=True)]
    for check in EXAM_CHECKS:
        for i in range(EXAM_SIZE):
            lines.append(json.dumps({"check": check, "i": i, **episode_to_json(make_episode(check, i))},
                                    sort_keys=True, separators=(",", ":")))
    return "\n".join(lines) + "\n"


def write_exam(directory=EXAM_DIR):
    """Write exam.jsonl and SHA256SUMS into directory (the exam folder, or anywhere else to prove the recipe)."""
    directory = Path(directory)
    text = exam_text()
    directory.mkdir(exist_ok=True)
    (directory / "exam.jsonl").write_text(text)
    digest = hashlib.sha256(text.encode()).hexdigest()
    (directory / "SHA256SUMS").write_text(f"{digest}  exam.jsonl\n")
    return digest


def exam_digest():
    """The recorded fingerprint, after checking the file still matches it."""
    recorded = (EXAM_DIR / "SHA256SUMS").read_text().split()[0]
    actual = hashlib.sha256((EXAM_DIR / "exam.jsonl").read_bytes()).hexdigest()
    if actual != recorded:
        raise RuntimeError(f"exam.jsonl changed: sha256 {actual}, recorded {recorded}")
    return recorded


if __name__ == "__main__":
    import sys
    if "--write-exam" in sys.argv:
        print(write_exam())
