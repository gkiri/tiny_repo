"""data.py - the demonstrations, the pointing scenes and the exam, as batches (module 4).

What is stored is compact states, never pictures: a picture is drawn when a batch asks for it (render.py), so
6,000 demonstrations and 100,000 pointing scenes fit in a few megabytes of training/tiny_vla/manifests/.

  - Sentences: training demonstrations and pointing scenes, and the validation frames, are said in the six
    training sentences of words.TRAIN_DATA_TEMPLATES, equally often (ruling 4). The exam, the validation layouts
    (val_layouts) and the release scenes keep the exam's three (words.TRAIN_TEMPLATES).
  - A demonstration (SPEC section 2): one familiar layout, one of the 8 orders, a disturbance level, and the
    operator's run of up to 80 ticks. Every frame of it is a training example, labelled with the operator's next
    8 commands from that exact state in a noise-free copy of the bench (demonstrator.chunk).
  - A pointing scene (SPEC section 4): one frame, the magnet anywhere outside the held-out corner, holding a badge
    in a third of them. The badge it holds is drawn uniformly and independently of the order, so a held badge
    never tells the model which badge the words name; the labels are where the named badge and tray are.
  - The exam: read from exam/exam.jsonl, whose sha256 was recorded before any data existed.

The interface lane B trains against (SPEC section 10):
    demo_batch(rng, n)      -> dict(image uint8[n,96,96,3], words int64[n,16], state float32[n,3],
                                    actions int8[n,8,3], badge_xy int16[n,2], tray_xy int16[n,2])
    pointing_batch(rng, n)  -> the same dict without actions
    exam_layouts(check)     -> a list of bench.Episode: "1".."6", "blank"
    val_layouts(check)      -> the same recipe on the validation streams: "1", "5", "6" (200 each)
rng is a numpy Generator (it only chooses which stored examples to draw). split="val" draws instead from 300
validation demonstrations and 5,000 validation pointing scenes, rebuilt from their own streams: fresh familiar
scenes that training never saw. actions are whole numbers: dx and dy in [-4, 4], magnet 0 (off) or 1 (on).
state is the robot state token, already in [-1, 1] (bench.scaled_state). Frames are drawn uniformly from all the
frames of all demonstrations, so longer demonstrations give more frames.

`python -m training.tiny_vla.data --write` builds the manifests (it refuses if the exam's hash does not match);
`--check` rebuilds them from the seeds and compares.
"""
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

from .bench import (BX, BY, HELD, HI, LO, MX, MY, ON, RECORD, TX, TY, OUTCOMES, Order, State, inside, place,
                    to_record)
from .demonstrator import chunk, demonstrate
from .render import render_batch
from .splits import (EXAM_DIR, EXAM_SIZE, REGION, VAL_CHECKS, episode_from_json, exam_digest, familiar_layout,
                     make_episode, stream, train_order)
from . import words

HERE = Path(__file__).resolve().parent
MANIFESTS = HERE / "manifests"
SIZES = {"train": (6000, 100000), "val": (300, 5000)}
WORKERS = 4


# --- making one example -----------------------------------------------------------------------------------------------

def operator_keeps_out(layout):
    """Does the operator, without bumps, keep every badge out of the held-out corner in all 8 orders of this layout?

    The layout sampler checks straight paths from badge centre to tray centre. The operator switches on up to 2
    units early (ruling 1), so the badge it carries can start up to 2 off that line, and in about 1 run in 600 that
    grazes the corner. Asked of all 8 orders at once, never just the one in play, so the rule says nothing about
    which order is drawn.
    """
    for badge in range(4):
        for tray in range(2):
            states, _, _ = demonstrate(layout, Order(badge, tray), 0, None)
            if any(inside(b, REGION) for s in states for b in s.badges):
                return False
    return True


def make_demo(split, index):
    """Demonstration `index` of a split: (layout, order, level, states, outcome).

    The layout must pass operator_keeps_out. If a disturbance then pushes the carried badge into the held-out corner,
    the disturbances are drawn again (the layout and order stay), so no training frame ever shows a badge there.
    """
    rng = stream(f"{split}-demo", index)
    layout = familiar_layout(rng)
    while not operator_keeps_out(layout):
        layout = familiar_layout(rng)
    order = train_order(rng, words.TRAIN_DATA_TEMPLATES)
    level = rng.below(4)
    for _ in range(10000):
        states, _, result = demonstrate(layout, order, level, rng)
        if not any(inside(b, REGION) for s in states for b in s.badges):
            return layout, order, level, states, result
    raise RuntimeError(f"make_demo: {split} {index} keeps entering the held-out corner")


def make_pointing(split, index):
    """Pointing scene `index` of a split: (state, order)."""
    rng = stream(f"{split}-point", index)
    layout = familiar_layout(rng)
    order = train_order(rng, words.TRAIN_DATA_TEMPLATES)
    held = rng.below(4) if rng.below(3) == 0 else -1
    magnet = place(rng, LO, HI, LO, HI, lambda m: not inside(m, REGION))
    badges = list(layout.badges)
    if held >= 0:
        badges[held] = magnet
    state = State(layout.kinds, tuple(badges), layout.trays, magnet, on=int(held >= 0), held=held,
                  picked=(1 << held) if held >= 0 else 0)
    return state, order


def _sentence_ids(kinds, order):
    return words.encode(words.sentence(kinds[order.badge], order.tray, order.template))


def _demo_rows(args):
    split, lo, hi = args
    rows = []
    for i in range(lo, hi):
        layout, order, level, states, result = make_demo(split, i)
        rows.append(dict(
            kinds=layout.kinds, badges=layout.badges, trays=layout.trays, magnet=layout.magnet,
            order=(order.badge, order.tray, order.template), level=level, outcome=result,
            track=[(s.magnet[0], s.magnet[1], s.on, s.held + 1) for s in states],
            actions=[chunk(s, order) for s in states]))
    return rows


def _pointing_rows(args):
    split, lo, hi = args
    rows = []
    for i in range(lo, hi):
        s, order = make_pointing(split, i)
        rows.append((to_record(s), (order.badge, order.tray, order.template)))
    return rows


def _parallel(fn, split, n, workers=WORKERS, piece=250):
    jobs = [(split, lo, min(n, lo + piece)) for lo in range(0, n, piece)]
    if workers <= 1:
        parts = [fn(j) for j in jobs]
    else:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(workers, initializer=os.nice, initargs=(10,)) as pool:
            parts = pool.map(fn, jobs)
    return [r for p in parts for r in p]


def build_demos(split, n, workers=WORKERS):
    """All demonstrations of a split as compact arrays: one row per demonstration, one per frame."""
    rows = _parallel(_demo_rows, split, n, workers)
    lengths = np.array([len(r["track"]) for r in rows], dtype=np.int32)
    return dict(
        kinds=np.array([r["kinds"] for r in rows], dtype=np.uint8),
        badges=np.array([r["badges"] for r in rows], dtype=np.uint8),
        trays=np.array([r["trays"] for r in rows], dtype=np.uint8),
        magnet=np.array([r["magnet"] for r in rows], dtype=np.uint8),
        order=np.array([r["order"] for r in rows], dtype=np.uint8),
        level=np.array([r["level"] for r in rows], dtype=np.uint8),
        outcome=np.array([r["outcome"] for r in rows], dtype=np.uint8),
        length=lengths,
        track=np.array([t for r in rows for t in r["track"]], dtype=np.uint8),
        actions=np.array([a for r in rows for a in r["actions"]], dtype=np.int8))


def build_pointing(split, n, workers=WORKERS):
    rows = _parallel(_pointing_rows, split, n, workers, piece=2500)
    rec = np.array([r[0] for r in rows], dtype=np.int16)
    rec[:, HELD] += 1                       # held -1..3 stored as 0..4
    rec[:, RECORD - 1] += 1                 # lamp -1 stored as 0
    return dict(records=rec.astype(np.uint8), order=np.array([r[1] for r in rows], dtype=np.uint8))


def digest(arrays):
    """sha256 over a dict of arrays, in key order: the fingerprint the manifest records."""
    h = hashlib.sha256()
    for k in sorted(arrays):
        a = np.ascontiguousarray(arrays[k])
        h.update(f"{k}:{a.dtype.str}:{a.shape};".encode())
        h.update(a.tobytes())
    return h.hexdigest()


# --- the manifests ---------------------------------------------------------------------------------------------------------

def write_manifests(workers=WORKERS):
    exam = exam_digest()                    # refuses if the exam file changed since it was hashed
    MANIFESTS.mkdir(exist_ok=True)
    demos, pointing = build_demos("train", SIZES["train"][0], workers), build_pointing("train", SIZES["train"][1], workers)
    np.savez_compressed(MANIFESTS / "demos.npz", **demos)
    np.savez_compressed(MANIFESTS / "pointing.npz", **pointing)
    counts = np.bincount(demos["outcome"], minlength=len(OUTCOMES))
    per_level = {}
    for lv in range(4):
        m = demos["level"] == lv
        per_level[str(lv)] = dict(demos=int(m.sum()), frames=int(demos["length"][m].sum()),
                                  success=int((demos["outcome"][m] == 1).sum()))
    manifest = {
        "about": "Tiny VLA training data as compact states (data.py). Rebuild and compare: "
                 "python -m training.tiny_vla.data --check",
        "exam_sha256": exam,
        "demos": {"count": int(len(demos["length"])), "frames": int(demos["length"].sum()),
                  "sha256": digest(demos), "outcomes": {OUTCOMES[i]: int(c) for i, c in enumerate(counts) if c},
                  "per_level": per_level},
        "pointing": {"count": int(len(pointing["order"])), "holding": int((pointing["records"][:, HELD] > 0).sum()),
                     "sha256": digest(pointing)},
        "files": {f: hashlib.sha256((MANIFESTS / f).read_bytes()).hexdigest() for f in ("demos.npz", "pointing.npz")},
    }
    (MANIFESTS / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def check_manifests(workers=WORKERS):
    """Rebuild the training data from the seeds and compare with the stored manifests."""
    manifest = json.loads((MANIFESTS / "MANIFEST.json").read_text())
    ok = digest(build_demos("train", manifest["demos"]["count"], workers)) == manifest["demos"]["sha256"]
    ok &= digest(build_pointing("train", manifest["pointing"]["count"], workers)) == manifest["pointing"]["sha256"]
    ok &= digest(dict(np.load(MANIFESTS / "demos.npz"))) == manifest["demos"]["sha256"]
    ok &= digest(dict(np.load(MANIFESTS / "pointing.npz"))) == manifest["pointing"]["sha256"]
    return bool(ok)


# --- loading: compact states for every frame -------------------------------------------------------------------------------

@lru_cache(maxsize=None)
def demo_frames(split="train"):
    """Every frame of a split's demonstrations: records [F, 21], words [F, 16], actions [F, 8, 3], target [F, 2]
    (badge index, tray index), demo [F] (which demonstration) and tick [F]."""
    if split == "train":
        d = dict(np.load(MANIFESTS / "demos.npz"))
    else:
        d = build_demos(split, SIZES[split][0])
    n, length = len(d["length"]), d["length"]
    demo = np.repeat(np.arange(n), length)
    tick = np.concatenate([np.arange(k) for k in length]).astype(np.int16)
    rec = np.zeros((len(demo), RECORD), dtype=np.int16)
    rec[:, 0:4] = d["kinds"][demo]
    rec[:, BX:BX + 4] = d["badges"][demo, :, 0]
    rec[:, BY:BY + 4] = d["badges"][demo, :, 1]
    rec[:, TX:TX + 2] = d["trays"][demo, :, 0]
    rec[:, TY:TY + 2] = d["trays"][demo, :, 1]
    track = d["track"].astype(np.int16)
    rec[:, MX], rec[:, MY], rec[:, ON], rec[:, HELD] = track[:, 0], track[:, 1], track[:, 2], track[:, 3] - 1
    rec[:, RECORD - 1] = -1
    held = np.nonzero(rec[:, HELD] >= 0)[0]
    rec[held, BX + rec[held, HELD]] = rec[held, MX]          # a held badge sits at the magnet
    rec[held, BY + rec[held, HELD]] = rec[held, MY]
    order = d["order"].astype(np.int64)
    sentences = np.array([_sentence_ids(tuple(int(k) for k in d["kinds"][i]),
                                        _Order(*order[i])) for i in range(n)], dtype=np.int64)
    return dict(records=rec, words=sentences[demo], actions=d["actions"], target=order[demo, :2], demo=demo, tick=tick)


@lru_cache(maxsize=None)
def pointing_scenes(split="train"):
    d = dict(np.load(MANIFESTS / "pointing.npz")) if split == "train" else build_pointing(split, SIZES[split][1])
    rec = d["records"].astype(np.int16)
    rec[:, HELD] -= 1
    rec[:, RECORD - 1] -= 1
    order = d["order"].astype(np.int64)
    sentences = np.array([_sentence_ids(tuple(int(k) for k in rec[i, 0:4]), _Order(*order[i]))
                          for i in range(len(rec))], dtype=np.int64)
    return dict(records=rec, words=sentences, target=order[:, :2])


class _Order:
    def __init__(self, badge, tray, template):
        self.badge, self.tray, self.template = int(badge), int(tray), int(template)


def _batch(src, idx):
    rec = src["records"][idx]
    n = len(idx)
    badge, tray = src["target"][idx, 0], src["target"][idx, 1]
    rows = np.arange(n)
    scale = HI - LO
    state = np.stack([(2 * rec[:, MX] - LO - HI) / scale, (2 * rec[:, MY] - LO - HI) / scale,
                      2.0 * rec[:, ON] - 1.0], axis=1).astype(np.float32)
    return dict(image=render_batch(rec), words=src["words"][idx], state=state,
                badge_xy=np.stack([rec[rows, BX + badge], rec[rows, BY + badge]], axis=1).astype(np.int16),
                tray_xy=np.stack([rec[rows, TX + tray], rec[rows, TY + tray]], axis=1).astype(np.int16))


def demo_batch(rng, n, split="train"):
    """n demonstration frames, drawn uniformly over all frames, with their 8-command labels."""
    src = demo_frames(split)
    idx = rng.integers(0, len(src["records"]), n)
    out = _batch(src, idx)
    out["actions"] = src["actions"][idx]
    return out


def pointing_batch(rng, n, split="train"):
    """n pointing scenes, drawn uniformly."""
    src = pointing_scenes(split)
    return _batch(src, rng.integers(0, len(src["records"]), n))


# --- the exam and the validation layouts -------------------------------------------------------------------------------------

@lru_cache(maxsize=None)
def _exam():
    exam_digest()
    out = {}
    for line in (EXAM_DIR / "exam.jsonl").read_text().splitlines()[1:]:
        d = json.loads(line)
        out.setdefault(d["check"], []).append(episode_from_json(d, d["check"], d["i"]))
    return out


def exam_layouts(check):
    """The exam's episodes for one check ("1".."6" or "blank"), the same for every policy."""
    return list(_exam()[str(check)])


@lru_cache(maxsize=None)
def _val(check):
    return tuple(make_episode(check, i, split="val") for i in range(EXAM_SIZE))


def val_layouts(check):
    """Validation episodes made by the exam's recipe on the validation streams: checks "1", "5" and "6" only,
    since the others would need held-out kinds, corners or sentences."""
    if str(check) not in VAL_CHECKS:
        raise ValueError(f"validation has checks {VAL_CHECKS}, not {check!r}")
    return list(_val(str(check)))


if __name__ == "__main__":
    import sys
    os.nice(10)
    if "--write" in sys.argv:
        print(json.dumps(write_manifests(), indent=2))
    if "--check" in sys.argv:
        print("manifests rebuild identically:", check_manifests())
