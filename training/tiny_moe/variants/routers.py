"""Four ways to change Troupe's router, one part at a time (course unit U5, modules X14 to X17).

Each variant is Troupe (model.py) with one difference, and everything else (attention, norms, the
experts' shape, the balance loss, train.py's recipe) is left as it is:

    granular  X15  16 experts of hidden 256, 4 awake. The same numbers in the experts, stored and awake.
    shared    X16  one expert every token uses, plus 1 chosen from 7. Experts of 512: 8 stored, 2 awake.
    bias      X17  DeepSeek-V3's balancing: a per-expert bias decides who is chosen, never the weights,
                   and no balance loss (train it with --alpha 0).
    table3    X14  layers 1 to 3 take each token's pair from a fixed table of token ids, as DeepSeek-V4's
                   first three layers do; the router there only sets the two weights.

Sizes (stored / awake per token; model.count_params counts both, test_routers.py asserts them):

    troupe     21,511,424 / 7,355,648
    granular   21,523,712 / 7,367,936   router 256 -> 16 instead of 256 -> 8: +2,048 numbers a layer
    shared     21,509,888 / 7,354,112   router 256 -> 7: -256 numbers a layer
    bias       21,511,424 / 7,355,648   plus 8 bias numbers a layer, set by counting, not by training
    table3     21,511,424 / 7,355,648   plus a table of 4,096 x 2 expert numbers in each of layers 1 to 3

Equal size is exact for the experts and inexact for the router in two variants, by 0.06% (granular) and
0.007% (shared) of the stored numbers; shaving it back would mean unequal experts, so it stays.

`bias` and `table3` have exactly Troupe's parameters, so with the same seed they start from exactly
Troupe's weights (build_variant copies them) and read the same rows: a paired comparison.

Every layer here runs as model.py's loop ("loop", the version to read) or as fast.py's sorted or padded
dispatch (for training); test_routers.py holds the designs to the same outputs and gradients.
"""
import math
import os
import sys
from dataclasses import dataclass, replace

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import fast  # noqa: E402
from fast import FastMixture  # noqa: E402
from model import CONFIGS, Config, Expert, MixtureLayer, Troupe, choose, wide  # noqa: E402


@dataclass(frozen=True)
class VariantConfig(Config):
    variant: str = "troupe"
    gamma: float = 0.001      # bias: how far one step moves an expert's bias (DeepSeek-V3's value)
    table_layers: int = 0     # table3: how many layers, from the first, take their pair from the table


VARIANTS = {
    "granular": VariantConfig("granular", "mixture", 256, experts=16, awake=4, variant="granular"),
    "shared": VariantConfig("shared", "mixture", 512, experts=7, awake=1, variant="shared"),
    "bias": VariantConfig("bias", "mixture", 512, variant="bias"),
    "table3": VariantConfig("table3", "mixture", 512, variant="table3", table_layers=3),
}
TRAIN_ALPHA = {"granular": None, "shared": None, "bias": 0.0, "table3": None}  # None: the race's troupe alpha
EXPECTED = {   # (stored, awake per token) at full size
    "troupe": (21_511_424, 7_355_648),
    "granular": (21_523_712, 7_367_936),
    "shared": (21_509_888, 7_354_112),
    "bias": (21_511_424, 7_355_648),
    "table3": (21_511_424, 7_355_648),
}


class Variant(FastMixture):
    """A mixture layer that runs either way: model.py's loop (design "loop") or fast.py's dispatch."""
    design = "loop"

    def run_experts(self, x, ids, real):
        if self.design == "loop":
            return MixtureLayer.forward(self, x, ids, real)
        return FastMixture.forward(self, x, ids, real)

    def forward(self, x, ids=None, real=None):
        return self.run_experts(x, ids, real)


# ------------------------------------------------------------------------------------------- X16
class SharedMixture(Variant):
    """One expert that every token uses, plus one of seven that the router chooses.

    out = Shared(x) + p * Expert_chosen(x), with p the chosen expert's chance over the seven, as DeepSeekMoE
    adds a shared expert. With one chosen expert the weight cannot be renormalised: p / p is always 1 and
    the router would learn nothing from the error, so the chance itself is the weight.
    """

    def __init__(self, cfg):
        super().__init__(cfg)
        self.shared = Expert(cfg.d, cfg.hidden)

    def route(self, x, ids=None):
        with torch.autocast(device_type=x.device.type, enabled=False):
            probs = F.softmax(self.router(wide(x.reshape(-1, x.shape[-1]))), dim=-1)
            weights, chosen = choose(probs, self.awake)            # the chance itself, not renormalised
        return probs, chosen, weights

    def forward(self, x, ids=None, real=None):
        out, routing = self.run_experts(x, ids, real)
        return out + self.shared(x), routing


# ------------------------------------------------------------------------------------------- X17
class BiasMixture(Variant):
    """DeepSeek-V3's balancing without a loss: who is chosen = the top 2 of (chance + bias); the weights
    come from the chances alone. After every training step each expert's bias moves by gamma: up if it
    had fewer than its share of the seats, down if more. The bias is counted, never trained.
    """

    def __init__(self, cfg):
        super().__init__(cfg)
        self.gamma = cfg.gamma
        self.register_buffer("bias", torch.zeros(cfg.experts))

    def route(self, x, ids=None):
        with torch.autocast(device_type=x.device.type, enabled=False):
            probs = F.softmax(self.router(wide(x.reshape(-1, x.shape[-1]))), dim=-1)
            _, chosen = choose(probs + self.bias, self.awake)      # the bias decides who ...
            top_p = probs.gather(-1, chosen)                       # ... the chances alone set the weights
            weights = top_p / top_p.sum(-1, keepdim=True)
        return probs, chosen, weights

    def forward(self, x, ids=None, real=None):
        out, routing = self.run_experts(x, ids, real)
        if self.training and torch.is_grad_enabled():
            self.nudge(routing["f"])
        return out, routing

    @torch.no_grad()
    def nudge(self, f):
        """f: each expert's share of this batch's seats (real tokens only). The even share is 1 / experts."""
        self.bias += self.gamma * torch.sign(1.0 / f.numel() - f)


# ------------------------------------------------------------------------------------------- X14
class TableMixture(Variant):
    """Each token id always gets the same two experts, from a fixed table (DeepSeek-V4's hash layers).
    The router only sets the two weights: its chances over the pair, renormalised. Nothing can change
    who is chosen, so the balance number is reported but carries no gradient here.
    """

    def __init__(self, cfg):
        super().__init__(cfg)
        self.register_buffer("pairs", torch.zeros(cfg.vocab, cfg.awake, dtype=torch.long))

    def route(self, x, ids=None):
        with torch.autocast(device_type=x.device.type, enabled=False):
            probs = F.softmax(self.router(wide(x.reshape(-1, x.shape[-1]))), dim=-1)
            chosen = self.pairs[ids.reshape(-1)]                   # who: the table
            top_p = probs.gather(-1, chosen)                       # how much: the router
            weights = top_p / top_p.sum(-1, keepdim=True)
        return probs, chosen, weights

    def forward(self, x, ids=None, real=None):
        out, routing = self.run_experts(x, ids, real)
        routing["balance"] = routing["balance"].detach()
        return out, routing


def balanced_pairs(counts, experts, awake=2):
    """A fixed table [vocab, awake]: the most frequent token ids first, each given the `awake` experts with
    the least work so far (ties: the lower number), then its count is added to theirs. Ids never seen
    count 0 and are dealt out last, in order. counts: occurrences of each id in the training rows."""
    counts = np.asarray(counts, dtype=np.float64)
    load = np.zeros(experts)
    pairs = np.zeros((len(counts), awake), dtype=np.int64)
    dealt = 0
    for i in np.argsort(-counts, kind="stable"):
        if counts[i] > 0:
            pick = np.lexsort((np.arange(experts), load))[:awake]
        else:                                                      # unseen: deal in turn
            pick = (dealt + np.arange(awake)) % experts
            dealt += awake
        pairs[i] = np.sort(pick)
        load[pick] += counts[i]
    return torch.from_numpy(pairs)


LAYERS = {"shared": SharedMixture, "bias": BiasMixture, "table3": TableMixture}


# ------------------------------------------------------------------------------------------- build
def build_variant(which, counts=None, **overrides):
    """A model by name: Troupe's names (model.CONFIGS) or a variant's, optionally shrunk for tests.

    counts: token id counts over the training rows; needed only to make table3's table.
    With the same torch seed, bias and table3 start from exactly the weights Troupe would start from."""
    if which in CONFIGS:
        return Troupe(replace(CONFIGS[which], **overrides))
    cfg = replace(VARIANTS[which], **overrides)
    model = Troupe(cfg)                                            # Troupe's start, with the variant's shapes
    if cfg.variant in LAYERS:
        for i, block in enumerate(model.blocks):
            if cfg.variant == "table3" and i >= cfg.table_layers:
                continue                                           # layers past the table keep their router
            old, new = block.ff, LAYERS[cfg.variant](cfg)
            new.load_state_dict(old.state_dict(), strict=False)    # the same router and experts as Troupe's start
            block.ff = new
            if cfg.variant == "table3":                            # no counts (loading a file): the file's table
                c = np.zeros(cfg.vocab) if counts is None else np.asarray(counts)[:cfg.vocab]
                new.pairs.copy_(balanced_pairs(np.pad(c, (0, cfg.vocab - len(c))), cfg.experts, cfg.awake))
    if cfg.variant == "shared":                                    # the new shared experts: Troupe's init rule
        small = cfg.std / math.sqrt(2 * cfg.layers)
        for block in model.blocks:
            for name, p in block.ff.shared.named_parameters():
                torch.nn.init.normal_(p, 0.0, small if name.startswith("w2") else cfg.std)
    return model


def speed_up(model, design="sorted", compile=False):
    """fast.speed_up for any model here: model.py's layers switch class as fast.use does; a variant's layer
    keeps its class and switches its design."""
    for layer in model.mixture_layers():
        if isinstance(layer, Variant):
            assert design in fast.DESIGNS, design
            layer.design = design
        elif design == "loop":
            layer.__class__ = MixtureLayer
        else:
            layer.__class__ = FastMixture
            layer.design = design
    note = {"design": design if model.mixture_layers() else "dense", "compile": bool(compile)}
    if compile:
        return torch.compile(model), note
    return model, note


def from_checkpoint(path, device="cpu"):
    """Rebuild any model train_variant.py or train.py wrote (ckpt.pt, final.pt or a 16-bit weights file)."""
    state = torch.load(path, map_location="cpu", weights_only=False)
    cfg = state["config"]
    if cfg.get("variant", "troupe") in VARIANTS:
        model = build_variant(cfg["variant"], **cfg)             # the table and the biases come from the file
    else:
        model = Troupe(Config(**{k: v for k, v in cfg.items() if k in Config.__dataclass_fields__}))
    model.load_state_dict(state["model"])                         # copy_ turns 16-bit numbers back into float32
    return model.to(device)


def token_counts(folder, split="train", vocab=4096, chunk=4096):
    """Occurrences of every token id over a split's real positions, read in chunks (the file is 780 MB)."""
    tokens = np.load(os.path.join(folder, f"{split}.tokens.npy"), mmap_mode="r")
    doc = np.load(os.path.join(folder, f"{split}.doc.npy"), mmap_mode="r")
    counts = np.zeros(vocab, dtype=np.int64)
    for i in range(0, len(tokens), chunk):
        t, d = np.asarray(tokens[i:i + chunk]), np.asarray(doc[i:i + chunk])
        counts += np.bincount(t[d != 0].astype(np.int64), minlength=vocab)[:vocab]
    return counts
