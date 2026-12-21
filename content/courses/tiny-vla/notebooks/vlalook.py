"""vlalook.py - the pictures of Tiny VLA's notebooks: the bench's own colours and the course's look (LOOK.md).

A notebook's "Pictures" cell imports this file; a learner need not read it. Every drawing is driven by a bench state or a
record, at one fixed scale: nothing is nudged for looks.
  - camera(ax, state)   the camera view: the model's own 96 x 96 picture, as square pixels, never smoothed;
  - score(ax, chunk)    one plan of 8 commands (LOOK section 4): across is robot time, left is now; each column holds the
                        course's one mark: a small dot, its arrow for (dx, dy) (a dot alone means "stay still"), and the
                        magnet's ring drawn round the dot (open = off, filled brass = on). A settled plan is ink; the
                        part carried out, brass;
  - route(ax, points)   a path on the bench, as a thin line;
  - ring, tag           "you are here" (lit: a plum; ink around a plum badge) and a small grey label.
Colours belong to the badges and the magnet; axes, arrows, words and numbers are ink and grey.
"""
import json
import os

import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
PALETTE = json.load(open(os.path.join(ROOT, "training", "tiny_vla", "sprites.json"), encoding="utf8"))["palette"]


def hex_of(rgb):
    return "#{:02x}{:02x}{:02x}".format(*rgb)


PAPER, INK, INK2, INK3, RULE = "#ffffff", "#202326", "#555b63", "#616975", "#d5d9de"
LIT = "#4c2a85"                                    # "you are here" (the house's plum)
NOISE = "#a3abb5"                                  # noise is grey
BADGE = {c["name"]: hex_of(c["body"]) for c in PALETTE["badges"]}
BRASS = hex_of(PALETTE["magnet_on"]["body"])       # the magnet on: bright brass
BRASS_EDGE = hex_of(PALETTE["magnet_on"]["edge"])
BRASS_DULL = hex_of(PALETTE["magnet_off"]["body"])
POLE = hex_of(PALETTE["magnet_on"]["studs"])       # its four small red poles
BENCH = hex_of(PALETTE["bench"])
TRAY = {t["name"]: hex_of(t["pattern"]) for t in PALETTE["trays"]}

plt.rcParams.update({"figure.facecolor": PAPER, "axes.facecolor": PAPER, "savefig.facecolor": PAPER,
                     "text.color": INK, "axes.edgecolor": RULE, "axes.labelcolor": INK2, "xtick.color": INK3,
                     "ytick.color": INK3, "font.size": 11, "axes.titlesize": 11, "axes.titlelocation": "left",
                     "axes.titlecolor": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 100})


def camera(ax, frame, title="", box=None):
    """The camera view of a bench State (or an image already drawn): square pixels. box = (x0, y0, x1, y1) zooms in."""
    if not isinstance(frame, np.ndarray):
        from training.tiny_vla.render import render_states
        frame = render_states([frame])[0]
    ax.imshow(frame, interpolation="nearest", extent=(-0.5, 95.5, 95.5, -0.5))
    if box is not None:                                # zoom in, never past the picture's edge
        ax.set_xlim(max(box[0], 0) - 0.5, min(box[2], 95) + 0.5)
        ax.set_ylim(min(box[3], 95) + 0.5, max(box[1], 0) - 0.5)
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(True)
        side.set_color(RULE)
    if title:
        ax.set_title(title)
    return ax


def route(ax, points, color=INK, width=1.4, **kw):
    """A path on the bench through whole-pixel points (x, y)."""
    xs, ys = zip(*points)
    ax.plot(xs, ys, color=color, lw=width, solid_capstyle="round", **kw)


def ring(ax, xy, color=LIT, radius=9.5, width=2.0):
    ax.add_patch(plt.Circle(xy, radius, fill=False, color=color, lw=width))


def tag(ax, xy, text, dx=0, dy=-19, color=INK2, size=9, ha="center"):
    """A small grey label, by default centred under the point (offsets in points; up is positive)."""
    ax.annotate(text, xy, xytext=(dx, dy), textcoords="offset points", color=color, fontsize=size, ha=ha, va="center",
                bbox={"boxstyle": "round,pad=0.15", "facecolor": PAPER, "edgecolor": "none", "alpha": 0.85})


def box(ax, rect, color=INK3, style="--", width=1.0):
    """An inclusive pixel rectangle (x0, y0, x1, y1) outlined on a camera view."""
    x0, y0, x1, y1 = rect
    ax.add_patch(plt.Rectangle((x0 - 0.5, y0 - 0.5), x1 - x0 + 1, y1 - y0 + 1, fill=False, ls=style, lw=width,
                               color=color))


def mark(ax, xy, dx, dy, magnet, tone=INK, per_pixel=0.11, rim=INK3, lw=1.5):
    """The course's one mark (LOOK section 4), in the Lab's proportions: a dot; its arrow for the move (dx, dy) in
    pixels, drawn to scale (per_pixel page units per pixel, y down as on the bench); and the magnet's ring round the
    dot, filled brass when on, open when off. The ring's radius is 0.85 of a one-pixel move, so every move shows."""
    x0, y0 = xy
    radius = 0.85 * per_pixel
    ax.add_patch(plt.Circle((x0, y0), radius, zorder=2, lw=1.2, facecolor=BRASS if magnet else PAPER,
                            edgecolor=BRASS_EDGE if magnet else rim))
    if dx or dy:
        ax.annotate("", xy=(x0 + dx * per_pixel, y0 - dy * per_pixel), xytext=(x0, y0), zorder=3,
                    arrowprops={"arrowstyle": "-|>", "color": tone, "lw": lw, "shrinkA": 0, "shrinkB": 0,
                                "mutation_scale": 9})
    ax.add_patch(plt.Circle((x0, y0), 0.42 * radius, zorder=4, lw=0, facecolor=tone))


def score(ax, chunk, carried=0, title="", color=INK):
    """One plan of 8 commands (dx, dy, magnet 0/1) as LOOK's score: across is robot time, left is now.

    carried: how many columns, from the left, are being carried out (drawn brass); the rest of the plan is `color`.
    """
    chunk = np.asarray(chunk)
    for k, (dx, dy, magnet) in enumerate(chunk):
        tone = BRASS_EDGE if k < carried else color
        mark(ax, (k, 0.0), dx, dy, magnet, tone, per_pixel=0.11, lw=1.6)
    ax.set_xlim(-0.6, len(chunk) - 0.4)
    ax.set_ylim(-0.55, 0.55)
    ax.set_aspect("equal")
    ax.set_xticks(range(len(chunk)))
    ax.set_xticklabels([str(k + 1) for k in range(len(chunk))], color=INK3, fontsize=8)
    ax.set_yticks([])
    for name in ("left", "top", "right"):
        ax.spines[name].set_visible(False)
    ax.spines["bottom"].set_color(RULE)
    if title:
        ax.set_title(title)
    return ax


def page(ax, rows, carried=0, title=""):
    """A flow page: one row of 8 marks per flow step, noise at the top, the plan at the bottom. Down is flow time.

    rows: unit-scale chunks [K + 1, 8, 3], row 0 the noise. A mark is a dot, the move (dx, dy) as an arrow from it
    (1 = 4 pixels), and the magnet as a ring round the dot, brass when its value is above 0 (on). Each mark leaves one
    thin thread to the row below.
    carried: on the plan row, how many columns from the left are carried out (brass).
    """
    rows = np.asarray(rows, dtype=float)
    last = len(rows) - 1
    for k in range(rows.shape[1]):                     # the threads: where each column's arrow tip went
        tips = [(k + 0.4 * r[k, 0], -i - 0.4 * r[k, 1]) for i, r in enumerate(rows)]
        ax.plot(*zip(*tips), color=RULE, lw=0.8, zorder=1)
    for i, row in enumerate(rows):
        for k, (dx, dy, magnet) in enumerate(row):
            tone = (BRASS_EDGE if k < carried else INK) if i == last else NOISE
            mark(ax, (k, -i), 4 * dx, 4 * dy, magnet > 0, tone, per_pixel=0.1, rim=INK3 if i == last else NOISE)
    ax.set_xlim(-0.7, rows.shape[1] - 0.3)
    ax.set_ylim(-last - 0.7, 0.7)
    ax.set_aspect("equal")
    ax.set_xticks(range(rows.shape[1]), [str(k + 1) for k in range(rows.shape[1])], fontsize=8)
    names = ["noise"] + [f"step {i}" for i in range(1, last)] + ["plan"]
    ax.set_yticks([-i for i in range(last + 1)], names if last else ["plan"], fontsize=8)
    for name in ("top", "right"):
        ax.spines[name].set_visible(False)
    if title:
        ax.set_title(title)
    return ax


def caption(fig, text):
    fig.text(0.01, 0.01, text, color=INK3, fontsize=9, ha="left", va="bottom")
