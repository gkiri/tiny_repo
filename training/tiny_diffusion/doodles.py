"""doodles.py - doodles as numbers, and the noise they are blended with (Z2).

The doodles are Tiny ViT's: the 10 Quick, Draw! classes pinned in training/doodlevit (CC BY 4.0, "Quick,
Draw! Dataset, Google, Inc."), read through its own data.py, so the splits, the checksums and the
preprocessing are the pinned ones. Nothing is copied or downloaded here.

  pixels   uint8 0..255, bright strokes on a dark ground, [N, 1, 28, 28]
  numbers  float in [-1, 1]: the ground is -1, full ink is +1 (to_signed); the noise is a bell around 0
  noise    rfnoise's PCG32 normals, centred: (int + 6) / 4096. One seed gives one noise image, in Python,
           the browser and on a Pi

The followed objects (declared here before any model exists):
  [C] the cat. For noising, Tiny ViT's own validation cat, val[CAT_VAL_INDEX]. For drawing, seed CAT_SEED
      with class "cat"; if either pinned model's drawing (at its pinned K and w) is not called "cat" by
      DoodleViT, the backups follow in order (CAT_SEED_BACKUPS).
  [H] the half-doodle. Class cat, left half known (columns 0-13, HALF_MASK). The doodle: the first
      validation cat whose left half holds 40-60 % of its ink (half_doodle_index). Bitmaps carry no
      strokes, so the plan's "stroke count" is read as this share of ink.
"""
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # training/, so the pinned doodlevit package imports as itself
from doodlevit import data as quickdraw  # noqa: E402
import rfnoise  # noqa: E402

CLASSES = quickdraw.CLASSES  # airplane, apple, bicycle, cat, clock, fish, flower, house, star, umbrella
PIN = HERE.parent / "doodlevit" / "pin" / "PIN.json"
# Where the prepared doodles live: the folder DOODLE_DATA names, else a cache folder in your home directory.
DEFAULT_DATA = os.environ.get("DOODLE_DATA", str(Path.home() / ".cache" / "tiny-diffusion" / "quickdraw10_80k"))

CAT = CLASSES.index("cat")  # 3
CAT_VAL_INDEX = 1502  # Tiny ViT's validation cat; true of the pinned data only (a rebuild has another doodle there)
CAT_SEED = 1
CAT_SEED_BACKUPS = (2, 3)
HALF_COLUMNS = 14  # [H]: columns 0..13 are known, 14..27 are drawn


def load(directory=DEFAULT_DATA, split="train"):
    """One fixed split as (pixels uint8 [N,1,28,28], labels int64 [N]); checksums are verified by data.py."""
    images, labels, _ = quickdraw.load_split(directory, split)
    return torch.from_numpy(images).unsqueeze(1), torch.from_numpy(labels)


def is_pinned(directory=DEFAULT_DATA):
    """True only for the exact dataset DoodleViT was trained on (its manifest fingerprint)."""
    pinned = json.loads(PIN.read_text())["dataset_fingerprint"]
    return quickdraw.load_manifest(directory)["fingerprint"] == pinned


def to_signed(pixels):
    """uint8 0..255 -> float32 -1..1: the ground (0) becomes -1, full ink (255) becomes +1."""
    return pixels.float() / 127.5 - 1


def to_pixels(x):
    """float -1..1 -> uint8 0..255, rounded and clipped (a drawn doodle can overshoot)."""
    return ((x.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)


# --- the followed half-doodle -------------------------------------------------------------------------------------------

def half_mask(size=28):
    """[H]'s mask, [1, 28, 28] bool: True where the doodle is known (the left half)."""
    mask = torch.zeros(1, size, size, dtype=torch.bool)
    mask[..., :HALF_COLUMNS] = True
    return mask


def half_doodle_index(pixels, labels, cls=CAT, low=0.4, high=0.6):
    """The first image of class cls whose known half holds between low and high of its ink."""
    ink = pixels.float().flatten(1).sum(1)
    known_ink = (pixels.float() * half_mask(pixels.shape[-1])).flatten(1).sum(1)
    share = known_ink / ink.clamp(min=1)
    ok = (labels == cls) & (share >= low) & (share <= high)
    if not ok.any():
        raise ValueError("no doodle of this class meets the half-doodle rule")
    return int(ok.nonzero()[0])


# --- sampling noise: one seed, one doodle -------------------------------------------------------------------------------

class SeededNoise:
    """Every number of sampling noise, from rfnoise: one PCG32 stream per image, seeded by that image's seed.

    A draw takes the next n normals of each image's stream, centred, as (integer + 6) / 4096 (rfnoise.float_normals,
    exact in float32), filled row by row. So image b depends on seeds[b] only, never on its batch: one seed gives
    one doodle, here, in the browser and on a Pi. Each sampler says in its docstring in which order it draws.

    Centred, because the engine's CLT-12 normals have mean -6/4096: a long ancestral chain's many fresh draws
    would add that up (rfnoise's docstring says why, and why the engine keeps its integers).
    """

    def __init__(self, seeds, device="cpu"):
        self.streams = [rfnoise.PCG32(int(seed)) for seed in seeds]
        self.device = device

    def draw(self, shape=(1, 28, 28)):
        n = math.prod(shape)
        rows = [rfnoise.float_normals(stream, n) for stream in self.streams]
        return torch.from_numpy(np.stack(rows)).reshape(len(rows), *shape).to(self.device)


def save_grid(x, path, columns):
    """Save doodles x ([B,1,28,28] in -1..1) as one PNG, `columns` per row."""
    from PIL import Image

    pixels = to_pixels(x).squeeze(1).cpu().numpy()
    rows = math.ceil(len(pixels) / columns)
    sheet = np.zeros((rows * 28, columns * 28), dtype=np.uint8)
    for i, image in enumerate(pixels):
        r, c = divmod(i, columns)
        sheet[r * 28:(r + 1) * 28, c * 28:(c + 1) * 28] = image
    Image.fromarray(sheet).save(path)
