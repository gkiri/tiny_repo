"""Pre-training the vision encoder: three heads, one loss, one optimisation step.

Before the vision encoder (vision_encoder.py) joins the VLM, it is trained on a task of its own, starting from small
random weights: pre-training. Its teacher is the renderer, which knows what is in every pixel of every image it draws
(its ID pass). From that, each image gets three kinds of target, all computed, none labelled by hand
(targets_from_id_map):

    a class for every cell   the 32 × 32 class map: each cell of 8 × 8 pixels takes one of 23 classes, or IGNORE
    presence per patch       for each of the 64 patches and each of the 23 classes: is it there, yes or no?
    34 labels                for the whole image: the light, the time of day, the lamp, each thing's state, ...

Three heads, small Linear layers on top of the encoder's 64 patch tokens, turn the tokens into those three predictions
(PretrainHeads), and the loss grades each one against its targets (pretrain_loss). A target the image cannot show is
masked: it is left out of the loss, never taught as "no".

    image [B, 3, 256, 256] -> vision encoder -> patch tokens [B, 64, 256]
      -> class-map head   each token -> its patch's 4 × 4 cells × 23 classes  -> [B, 23, 32, 32]
      -> presence head    each token -> 23 yes/no scores                      -> [B, 64, 23]
      -> labels head      the tokens' mean -> 109 scores, cut into 34 heads   -> 34 × [B, 2 to 5]

One optimisation step (train_step) sets the learning rate (lr_at), runs the model forward, computes the loss, clears
the old gradients, computes new ones (backward), clips them to length 1 and lets AdamW update the weights. When
pre-training ends, the encoder is saved alone (save_encoder) and frozen: the VLM loads the encoder, never the heads.

The run these functions mirror trained on 100,000 rendered images, 64 at a time, for 23,430 steps; its encoder and its
heads are in the pin (pin/weights/). test_pretrain_encoder.py checks that this file computes what the run's own
training code computed.
"""
from __future__ import annotations

import io
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import Tensor, nn
from torch.utils.data import Dataset

from .vision_encoder import MEAN, STD, VisionConfig, VisionEncoder

# The 23 classes a cell or a patch can hold, in a fixed order (class k is CLASSES[k]).
CLASSES = ["room", "sill", "sky", "outside", "tree", "street_lamp", "clouds", "sun", "moon", "curtain", "lamp", "mug",
           "watering_can", "spray_bottle", "jade", "book", "ball", "cake", "pigeon", "robin", "cat", "hand", "cover"]
IGNORE = 255          # a cell no class can claim: the class map's loss skips it
CELLS = 4             # cells per patch side: a 32 px patch holds 4 × 4 cells of 8 × 8 pixels
CELL_MAJORITY = 32    # a cell takes the class that holds at least 32 of its 64 pixels
MIN_PIXELS = 8        # a class is present in a patch with at least 8 of its pixels there

# The 34 label heads for the whole image, name -> its classes, in a fixed order (the targets files' columns). A label
# the image cannot show is -1: the weather at night, the lamp when it is out of view, ...
_THINGS = ["jade", "watering_can", "cake", "ball", "cat", "bird", "mug", "book", "spray_bottle"]
HEADS = {
    "g/light": ["dark", "dim", "soft", "bright", "direct"],
    "g/time": ["dawn", "morning", "noon", "evening", "night"],
    "g/weather": ["clear", "cloudy", "rain", "storm", "snow"],
    "g/lamp": ["off", "on"],
    "g/curtain": ["open", "half", "closed"],
    "g/cover": ["no", "yes"],
    "g/outside_hidden": ["no", "yes"],
    "g/cat_where": ["away", "near", "on_sill", "staring"],
    **{f"state/{t}": ["absent", "faint", "clear"] for t in _THINGS},
    "colour/mug": ["white", "red", "blue", "yellow"],
    "colour/watering_can": ["green", "blue", "red"],
    "colour/ball": ["red", "blue", "yellow"],
    "colour/book": ["red", "blue", "green"],
    "colour/spray_bottle": ["white", "blue"],
    "colour/cat": ["orange", "grey", "white"],
    **{f"where/{t}": ["left", "middle", "right"] for t in _THINGS},
    "count/birds": ["0", "1", "2", "3"],
    "count/sill_things": ["0", "1", "2", "3", "4"],
}


class PretrainHeads(nn.Module):
    """The three heads on top of the vision encoder's 64 patch tokens, 128,500 parameters. Each turns the tokens into
    one kind of prediction, as scores (logits), and pretrain_loss grades them. They exist only for pre-training."""

    def __init__(self, width: int = 256, n_classes: int = len(CLASSES), heads=HEADS):
        super().__init__()
        self.n_classes = n_classes
        self.class_map = nn.Linear(width, CELLS * CELLS * n_classes)    # 256 → 368
        self.presence = nn.Linear(width, n_classes)                     # 256 → 23
        self.sizes = {h: len(v) for h, v in heads.items()}              # 34 heads
        self.labels = nn.Linear(width, sum(self.sizes.values()))        # 256 → 109

    def forward(self, tokens: Tensor) -> dict[str, Tensor]:
        B, N, _ = tokens.shape                          # [B, 64, 256]: the patch tokens
        g, K = math.isqrt(N), self.n_classes            # 8 patches a side, 23 classes
        # 368 = 4 × 4 cells × 23 classes, put in place: patchify, run backwards
        m = self.class_map(tokens).reshape(B, g, g, CELLS, CELLS, K)
        m = m.permute(0, 5, 1, 3, 2, 4).reshape(B, K, g * CELLS, g * CELLS)
        out = {"class_map": m, "presence": self.presence(tokens)}
        z = self.labels(tokens.mean(dim=1))             # the tokens' mean: [B, 109]
        for head, scores in zip(self.sizes, z.split(list(self.sizes.values()), dim=1)):
            out[head] = scores                          # e.g. out["g/lamp"]: [B, 2]
        return out


# The loss: three terms, one per head, added. Each has its own mask, for what an image cannot show:
#   the class map: cells marked IGNORE (no readable class holds half the cell);
#   presence: patches marked unsure (8 or more pixels of things the image's ground truth does not list);
#   the labels: labels marked -1.
# out: PretrainHeads' outputs. class_map int64 [B, 32, 32]; presence float [B, 64, 23] (1 = present); unsure bool
# [B, 64]; labels int64 [B, 34]; weights: class_weights() (rare classes weigh more).
def pretrain_loss(out, class_map, presence, unsure, labels, weights) -> dict:
    L = {"class_map": F.cross_entropy(out["class_map"], class_map, ignore_index=IGNORE,
                                      weight=weights["class_map"])}
    taught = ~unsure                              # patches whose presence can be read
    L["presence"] = F.binary_cross_entropy_with_logits(
        out["presence"][taught], presence[taught], pos_weight=weights["presence"],
    ) if taught.any() else out["presence"].sum() * 0  # no taught patch in the batch: 0
    by_head = [F.cross_entropy(out[h], labels[:, j], weight=weights[h], ignore_index=-1)
               for j, h in enumerate(HEADS) if (labels[:, j] >= 0).any()]
    L["labels"] = torch.stack(by_head).mean()     # the heads with a label in the batch
    L["total"] = L["class_map"] + L["presence"] + L["labels"]
    return L


def class_weights(class_counts, head_counts, presence_rate) -> dict[str, Tensor]:
    """Rare classes count for more. A class seen with frequency f weighs 1/√f, scaled so that the average target
    weighs 1, and a class never seen weighs 0 (the class map's 23 classes; each label head's own classes). In
    presence, a "yes" for a class present in a share p of the patches weighs √((1 − p)/p), kept between 1 and 10.
    It takes counts (count_targets), so the same rule serves the whole run or a small set of your own."""
    def inverse_sqrt(counts):
        counts = np.asarray(counts, dtype=np.float64)
        f = counts / max(counts.sum(), 1)
        w = np.where(counts > 0, 1 / np.sqrt(np.maximum(f, 1e-9)), 0.0)
        return torch.tensor(w / max((f * w).sum(), 1e-9), dtype=torch.float32)

    weights = {"class_map": inverse_sqrt(class_counts)}
    for head in HEADS:
        weights[head] = inverse_sqrt(head_counts[head])
    p = np.asarray(presence_rate, dtype=np.float64)
    weights["presence"] = torch.tensor(np.clip(np.sqrt((1 - p) / np.maximum(p, 1e-9)), 1, 10), dtype=torch.float32)
    return weights


def count_targets(class_map, presence, labels):
    """One targets file's counts, for class_weights: each class's cells (IGNORE left out), each head's labels (-1 left
    out), and each class's share of the patches where it is present. class_map [N, 32, 32]; presence bit-packed
    [N, 64, 3], as the targets files store it; labels [N, 34]."""
    K = len(CLASSES)
    class_counts = np.bincount(class_map[class_map != IGNORE], minlength=K)[:K]
    head_counts = {h: np.bincount(labels[:, j][labels[:, j] >= 0], minlength=len(v))
                   for j, (h, v) in enumerate(HEADS.items())}
    present = np.unpackbits(presence, axis=2)[:, :, :K].reshape(-1, K)
    return class_counts, head_counts, present.mean(0)


def param_groups(encoder: VisionEncoder, heads: PretrainHeads, weight_decay: float = 0.05) -> list[dict]:
    """Weight decay on the weight matrices (every parameter with 2 or more dimensions but the position embeddings);
    none on the biases, the LayerNorms' weights and the position embeddings."""
    decay, no_decay = [], []
    for name, p in [*encoder.named_parameters(), *heads.named_parameters()]:
        (decay if p.ndim >= 2 and name != "position_embedding" else no_decay).append(p)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]


def make_optimiser(encoder: VisionEncoder, heads: PretrainHeads, lr: float = 1e-3,
                   weight_decay: float = 0.05) -> torch.optim.AdamW:
    """AdamW over the encoder and the heads, with the run's settings."""
    return torch.optim.AdamW(param_groups(encoder, heads, weight_decay), lr=lr, betas=(0.9, 0.95))


def lr_at(step: int, total: int, peak: float = 1e-3, warm_frac: float = 0.05) -> float:
    """The learning rate at a step (counted from 0): a straight line up from 0 to the
    peak over the warm-up, then down along half a cosine, to 0 at the last step."""
    warm = max(1, int(warm_frac * total))     # warm-up: 1,171 of the run's 23,430 steps
    cosine = 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
    return peak * (step / warm if step < warm else cosine)


# One optimisation step on one batch: images [B, 3, 256, 256] and targets (class_map, presence, unsure, labels), as
# pretrain_loss takes them. It returns the batch's loss before the update, and the gradients' length before the clip.
def train_step(encoder, heads, optimiser, images, targets, weights, lr: float) -> dict:
    for group in optimiser.param_groups:          # the learning rate: lr_at(step)
        group["lr"] = lr
    L = pretrain_loss(heads(encoder(images)), *targets, weights)  # forward, the loss
    optimiser.zero_grad(set_to_none=True)         # clear the last step's gradients
    L["total"].backward()                         # the gradient for every weight
    norm = nn.utils.clip_grad_norm_([*encoder.parameters(), *heads.parameters()], 1.0)
    optimiser.step()                              # AdamW moves the weights
    return {**{k: v.item() for k, v in L.items()}, "grad_norm": norm.item()}


def save_encoder(encoder: VisionEncoder, path) -> None:
    """The vision encoder alone: its config and its 101 tensors, no head."""
    torch.save({"config": asdict(encoder.cfg), "state": encoder.state_dict()}, path)


def load_encoder(path) -> VisionEncoder:
    """A file written by save_encoder -> the vision encoder, every tensor matched by name (strict)."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    encoder = VisionEncoder(VisionConfig(**saved["config"]))
    encoder.load_state_dict(saved["state"], strict=True)
    return encoder.eval()


def load_heads(path) -> PretrainHeads:
    """The run's own heads, from the pin's weights/heads.pt. The file calls two of them
    by other names: map.* is the class-map head, present.* the presence head."""
    named = {"map": "class_map", "present": "presence", "labels": "labels"}
    state = {}
    for key, tensor in torch.load(path, map_location="cpu", weights_only=True).items():
        head, _, param = key.partition(".")       # e.g. "map", "weight"
        state[f"{named[head]}.{param}"] = tensor
    heads = PretrainHeads()
    heads.load_state_dict(state, strict=True)     # every tensor matched, none left over
    return heads.eval()


# One image's targets from its ID pass. id_map [256, 256]: each pixel's id (0 the room, 255 the sill, k the k-th thing
# in `visible`, the render's things in order). readable: the keys of the things the image's ground truth lists.
def targets_from_id_map(id_map, visible, readable, cover: bool = False):
    """-> the class map int64 [32, 32], presence bool [64, 23] and unsure bool [64]."""
    K = len(CLASSES)
    lut = torch.full((256,), IGNORE)              # each id's class (IGNORE: unreadable)
    if not cover:                                 # under a cover, only it is readable
        lut[0], lut[255] = CLASSES.index("room"), CLASSES.index("sill")
    for k, thing in enumerate(visible, start=1):
        if (thing["kind"] == "cover") if cover else (thing["key"] in readable):
            lut[k] = CLASSES.index(thing["kind"])
    pixels = lut[torch.as_tensor(np.array(id_map)).long()]      # [256, 256]: classes
    one_hot = F.one_hot(pixels.clamp(max=K), K + 1)[..., :K]    # IGNORE: in no class
    votes, best = one_hot.reshape(32, 8, 32, 8, K).sum((1, 3)).max(-1)   # each cell
    class_map = torch.where(votes >= CELL_MAJORITY, best, IGNORE)
    patches = one_hot.reshape(8, 32, 8, 32, K).sum((1, 3)).reshape(64, K)   # [64, 23]
    unread = (pixels == IGNORE).reshape(8, 32, 8, 32).sum((1, 3)).reshape(64)
    return class_map, patches >= MIN_PIXELS, unread >= MIN_PIXELS


class PretrainSet(Dataset):
    """Pre-training images and their targets: one folder of images (<id>.jpg) and one targets file (.npz) holding, for
    each image, its id, class map [32, 32], presence bit-packed [64, 3], unsure [64] and labels [34]. An item is
    (image [3, 256, 256] normalised as preprocess does, class map, presence [64, 23], unsure, labels).

    Augmentation (off by default) keeps every target true: with chance .3 a second JPEG pass (quality 70 to 95), and
    with chance .3 grey noise (spread .5 to 3, in pixel units of 0 to 255). No flips, crops or colour changes: left
    and right, places, light and colours are labels. Its draws are seeded by (seed, epoch, index), so a run repeats."""

    def __init__(self, images, targets, augment: bool = False, seed: int = 0):
        with np.load(targets) as z:
            self.ids = [str(i) for i in z["ids"]]
            self.class_map, self.presence = z["map32"], z["present"]
            self.unsure, self.labels = z["unsure"], z["labels"]
        self.files = [Path(images) / f"{i}.jpg" for i in self.ids]
        self.augment, self.seed, self.epoch = augment, seed, 0

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, i: int):
        image = Image.open(self.files[i]).convert("RGB")
        x = np.asarray(image, dtype=np.float32)
        if self.augment:
            x = augmented(image, x, np.random.default_rng([self.seed, self.epoch, i]))
        x = (torch.from_numpy(np.clip(x, 0, 255) / 255).permute(2, 0, 1) - MEAN) / STD
        presence = np.unpackbits(self.presence[i], axis=1)[:, :len(CLASSES)].astype(np.float32)
        return (x, torch.from_numpy(self.class_map[i].astype(np.int64)), torch.from_numpy(presence),
                torch.from_numpy(self.unsure[i].astype(np.bool_)), torch.from_numpy(self.labels[i].astype(np.int64)))


def augmented(image: Image.Image, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """PretrainSet's augmentation of one image (x: its pixels, float32 [256, 256, 3], 0 to 255)."""
    if rng.random() < 0.3:                        # a second JPEG pass, as an upload would get
        buffer = io.BytesIO()
        image.save(buffer, "JPEG", quality=int(rng.integers(70, 96)))
        x = np.asarray(Image.open(buffer).convert("RGB"), dtype=np.float32)
    if rng.random() < 0.3:                        # grey noise: the same on red, green and blue
        x = (x + rng.normal(0, rng.uniform(0.5, 3), x.shape[:2])[..., None]).astype(np.float32)
    return x
