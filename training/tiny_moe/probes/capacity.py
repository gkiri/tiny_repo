"""X19 · Expert capacity: model.py's mixture layer with a capacity, outside model.py, and the reading on the race's Troupes.

THE RULE (Switch Transformer's capacity, Fedus, Zoph and Shazeer 2021, section 2.2; written before any reading):
  In each layer, for the tokens of one batch (one forward call), the capacity of every expert is
        C = ceil(factor x assignments / experts),     assignments = 2 x the batch's real tokens
  (padding positions are not real tokens: they take no place and are never dropped; nothing real looks at them).
  Assignments are taken in order of position in the batch: row by row, left to right, a token's first choice before
  its second. An assignment that arrives at an expert already holding C is DROPPED: that expert adds nothing for that
  token. The token's other assignment keeps its own routing weight (not renormalised: the strict reading). A token
  that loses both gets nothing from the layer's experts and goes on with what it had on the residual path (attention
  has already run). factor None = no capacity: model.py's loop exactly (test_capacity.py holds it to model.py).
  A SECOND READING, named "renormalised": the same rule, but a token that loses one assignment gives its other expert
  the whole weight (1.0); a token that loses both still gets nothing.

Routes are not shared between factors: layer 1's routes come before any capacity, but every later layer routes what
the layers before it added, and that changes with the drops. So each factor is its own pass.

What a layer records for each call (CapacityMixture.sink): C, the real assignments that arrived at each expert, the
ones taken (at most C), the dropped count, and every position's number of lost assignments (0, 1 or 2). With
trace=True also each position's two assignments, a "dropped" flag for each, and, at the moment its first assignment
arrives, which experts are already full.

The reading (read()): one model, the validation split in batches of 64 rows in the split's order (as the race's
evaluation runs it: evaluate.py), for factors none, 2.0, 1.5, 1.25 and 1.0 (strict), then, if asked, the four factors
renormalised. Per layer and overall: the share of assignments dropped, the shares of real tokens that lose one and
that lose both (also by craft), the largest load (real assignments that arrived at one expert in one batch, and that
as a multiple of the even share assignments / experts: the factor that would have dropped nothing in that batch). The
validation loss by craft and the macro mean (the plain mean of the three crafts', SPEC 4). "none" is held to the
race's recorded loss of the same run (--race-result): exactly on a card under fp16 autocast like the race, and to
4 decimals on a CPU in float32. The followed scene: validation row 12 ALONE IN ITS BATCH (its C comes from its own 512
tokens), every factor, strict: layer 1's eight loads against the ceiling, every token's two assignments with flags and
the experts full when its first arrived, layer 1's eight router probabilities (they come before any capacity: checked
the same at every factor), and every layer's lost count per token.

Each finished setting is saved at once in OUT/partial.json; a stopped run started again keeps them and reads only
what is missing (the checkpoint's sha256 and the settings must match). With --max-passes 1 a run reads one missing
pass and exits 3 (more to do), so each pass can take the heavy lock alone (about 5 minutes); the run that reads the
last pass also reads the scene and writes capacity.json (exit 0).

    python -B training/tiny_moe/probes/capacity.py --ckpt CKPT --data DATA --out OUT/troupe-s1 \\
        --race-result training/tiny_moe/records/j2_race_v1/runs/troupe-s1/result.json [--renorm] [--rows 8]
    python -B training/tiny_moe/probes/capacity.py --toy OUT      # made-up records for builders (madeUp: true)

Tests: probes/test_capacity.py.
"""
import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from fractions import Fraction

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
TRAIN = os.path.dirname(HERE)
ROOT = os.path.abspath(os.path.join(TRAIN, "..", ".."))
sys.path.insert(0, TRAIN)
from evaluate import split_arrays  # noqa: E402
from model import MixtureLayer, balance_loss, build, from_checkpoint, token_losses, wide  # noqa: E402

FACTORS = (None, 2.0, 1.5, 1.25, 1.0)
CRAFTS = {1: "scene", 2: "draw", 3: "tune"}
SCENE_ROW = 12
BATCH = 64


def fname(factor):
    return "none" if factor is None else repr(float(factor))          # "2.0", "1.5", "1.25", "1.0"


def capacity_of(factor, assignments, experts):
    """C = ceil(factor x assignments / experts), in exact arithmetic (no float rounding at the edge)."""
    return math.ceil(Fraction(str(factor)) * assignments / experts)


def capacity_keep(chosen, real, factor, experts, trace=False):
    """chosen [N, k] (positions in batch order), real [N] bool. Returns (keep [N, k] bool, stats).

    The queue is chosen.reshape(-1): position 0's first choice, position 0's second, position 1's first, ...
    With factor None nothing is dropped and keep is all True (stats still count the loads)."""
    N, k = chosen.shape
    flat = chosen.reshape(-1)
    r = real.reshape(-1).repeat_interleave(k)                                  # [N k]: a real token's assignment
    hot = F.one_hot(flat, experts).to(torch.int64) * r[:, None].to(torch.int64)
    arrived = hot.sum(0)                                                       # real arrivals per expert
    assignments = int(r.sum())
    if factor is None:
        C, rank = None, None
        keep = torch.ones(N, k, dtype=torch.bool, device=chosen.device)
    else:
        C = capacity_of(factor, assignments, experts)
        rank = hot.cumsum(0)                                                   # arrivals so far, this one included
        mine = rank.gather(1, flat[:, None]).squeeze(1)
        keep = ((mine <= C) | ~r).view(N, k)
    lost = ((~keep) & real.reshape(-1, 1)).sum(1).to(torch.int8)               # 0, 1 or 2 per position
    st = {"C": C, "assignments": assignments, "arrived": arrived,
          "taken": arrived if C is None else arrived.clamp(max=C), "dropped": int(lost.long().sum()), "lost": lost}
    if trace:
        if C is None:
            full = torch.zeros(N, experts, dtype=torch.bool, device=chosen.device)
        else:
            before = (rank - hot)[0::k]                                        # arrivals before each first choice
            full = (before >= C) & real.reshape(-1, 1)
        st.update(keep=keep, chosen=chosen, full_at_arrival=full)
    return keep, st


class CapacityMixture(MixtureLayer):
    """model.py's mixture layer and loop, with a capacity. factor None and sink None: model.py's forward exactly."""
    factor = None
    renorm = False
    sink = None
    trace = False

    def forward(self, x, ids=None, real=None):
        B, T, d = x.shape
        probs, chosen, weights = self.route(x, ids)
        if real is None:
            real = torch.ones(B * T, dtype=torch.bool, device=x.device)
        keep, st = None, None
        if self.factor is not None or self.sink is not None:
            keep, st = capacity_keep(chosen, real, self.factor, len(self.experts), self.trace)
            if self.trace:
                st.update(weights=weights, probs=probs)
        mix = weights
        drop = self.factor is not None
        if drop and self.renorm:                                               # the second reading
            one = keep.sum(-1) == 1
            mix = weights.clone()
            mix[one] = keep[one].to(weights.dtype)                             # the kept one gets the whole weight
        flat = x.reshape(-1, d)
        out = torch.zeros_like(wide(flat))
        for e, expert in enumerate(self.experts):
            token, seat = torch.where((chosen == e) & keep if drop else chosen == e)
            if token.numel() == 0 or e in self.removed:
                continue
            y = expert(flat[token]) * mix[token, seat, None]
            out.index_add_(0, token, y.to(out.dtype))
        balance, f = balance_loss(probs, chosen, real)
        routing = {"chosen": chosen.view(B, T, -1), "weights": weights.view(B, T, -1),
                   "probs": probs.view(B, T, -1), "balance": balance, "f": f}
        if self.sink is not None:
            self.sink.append(st)
        return out.view(B, T, d), routing


def instrument(model):
    for layer in model.mixture_layers():
        layer.__class__ = CapacityMixture
    return model


def set_capacity(model, factor, renorm=False, sink=False, trace=False):
    for layer in model.mixture_layers():
        layer.factor, layer.renorm, layer.trace = factor, renorm, trace
        layer.sink = [] if sink else None


# ------------------------------------------------------------------------------------------------ the reading
class Tally:
    """Counts over batches for one setting (a factor, strict or renormalised)."""

    def __init__(self, layers, experts):
        self.L, self.E = layers, experts
        z = lambda: np.zeros(layers, dtype=np.int64)
        self.assign, self.dropped, self.one, self.both, self.real = z(), z(), z(), z(), z()
        self.craft = {c: {"real": z(), "one": z(), "both": z()} for c in CRAFTS.values()}
        self.largest, self.taken_max, self.c_max = z(), z(), z()
        self.largest_factor = np.zeros(layers)
        self.c_min = np.full(layers, np.iinfo(np.int64).max)
        self.loss_sum, self.count = np.zeros(4), np.zeros(4)

    def add(self, sinks, real, craft):
        """sinks: one stats dict per layer for this batch; real, craft: [B, T] numpy."""
        real, craft = real.reshape(-1), craft.reshape(-1)
        for l, st in enumerate(sinks):
            lost = st["lost"].cpu().numpy()
            arrived = st["arrived"].cpu().numpy()
            self.assign[l] += st["assignments"]
            self.dropped[l] += st["dropped"]
            self.one[l] += int(((lost == 1) & real).sum())
            self.both[l] += int(((lost == 2) & real).sum())
            self.real[l] += int(real.sum())
            for k, c in CRAFTS.items():
                sel = real & (craft == k)
                self.craft[c]["real"][l] += int(sel.sum())
                self.craft[c]["one"][l] += int(((lost == 1) & sel).sum())
                self.craft[c]["both"][l] += int(((lost == 2) & sel).sum())
            self.largest[l] = max(self.largest[l], int(arrived.max()))
            if st["assignments"]:
                self.largest_factor[l] = max(self.largest_factor[l], float(arrived.max()) * self.E / st["assignments"])
            if st["C"] is not None:
                self.c_min[l] = min(self.c_min[l], st["C"])
                self.c_max[l] = max(self.c_max[l], st["C"])
            self.taken_max[l] = max(self.taken_max[l], int(st["taken"].max().item()))

    def result(self):
        def share(a, b):
            return float(a / b) if b else None
        layers = []
        for l in range(self.L):
            layers.append({"layer": l + 1, "assignments": int(self.assign[l]), "dropped": int(self.dropped[l]),
                           "droppedShare": share(self.dropped[l], self.assign[l]), "realTokens": int(self.real[l]),
                           "loseOne": int(self.one[l]), "loseBoth": int(self.both[l]),
                           "loseOneShare": share(self.one[l], self.real[l]), "loseBothShare": share(self.both[l], self.real[l]),
                           "largestLoad": int(self.largest[l]), "largestLoadFactor": float(self.largest_factor[l]),
                           "largestTaken": int(self.taken_max[l]),
                           "ceiling": None if self.c_max[l] == 0 else [int(self.c_min[l]), int(self.c_max[l])],
                           "byCraft": {c: {"realTokens": int(v["real"][l]), "loseOne": int(v["one"][l]),
                                           "loseBoth": int(v["both"][l]), "loseOneShare": share(v["one"][l], v["real"][l]),
                                           "loseBothShare": share(v["both"][l], v["real"][l])}
                                       for c, v in self.craft.items()}})
        A, D, O, Bo, R = (int(x.sum()) for x in (self.assign, self.dropped, self.one, self.both, self.real))
        per = {CRAFTS[k]: float(self.loss_sum[k] / self.count[k]) for k in CRAFTS if self.count[k] > 0}
        return {"layers": layers,
                "overall": {"assignments": A, "dropped": D, "droppedShare": share(D, A), "tokenLayers": R,
                            "loseOne": O, "loseBoth": Bo, "loseOneShare": share(O, R), "loseBothShare": share(Bo, R),
                            "largestLoad": int(self.largest.max()), "largestLoadFactor": float(self.largest_factor.max())},
                "loss": {**per, "macro": float(np.mean(list(per.values()))) if per else None},
                "targets": {CRAFTS[k]: int(self.count[k]) for k in CRAFTS}}


@torch.no_grad()
def read(model, arrays, rows, factor, renorm=False, batch=BATCH, device=None, fp16=None):
    """One pass over rows (an index array) of (tokens, doc, craft) with every mixture layer at this capacity."""
    device = device or next(model.parameters()).device
    fp16 = (device.type == "cuda") if fp16 is None else fp16
    layers = model.mixture_layers()
    tally = Tally(len(layers), len(layers[0].experts))
    loss_sum = torch.zeros(4, dtype=torch.float64, device=device)              # added as evaluate.py adds them
    count = torch.zeros(4, dtype=torch.float64, device=device)
    rows = np.asarray(rows)
    for i in range(0, len(rows), batch):
        idx = rows[i:i + batch]
        tokens, doc, craft = (torch.from_numpy(np.asarray(a[idx], dtype=np.int64)).to(device) for a in arrays)
        set_capacity(model, factor, renorm, sink=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=fp16):
            logits, _, _ = model(tokens, doc, routing=True)
        losses, has = token_losses(logits, tokens, doc)
        c = craft[:, :-1]
        for k in CRAFTS:
            sel = has & (c == k)
            loss_sum[k] += losses[sel].double().sum()
            count[k] += sel.sum()
        tally.add([l.sink[0] for l in layers], (doc != 0).cpu().numpy(), craft.cpu().numpy())
    set_capacity(model, None)
    tally.loss_sum, tally.count = loss_sum.cpu().numpy(), count.cpu().numpy()
    return tally.result()


@torch.no_grad()
def scene(model, arrays, row, factors=FACTORS, device=None, fp16=None):
    """Row `row` alone in its batch, strict, every factor: layer 1 in full, every layer's lost count per token."""
    device = device or next(model.parameters()).device
    fp16 = (device.type == "cuda") if fp16 is None else fp16
    tokens, doc = (torch.from_numpy(np.asarray(a[row:row + 1], dtype=np.int64)).to(device) for a in arrays[:2])
    layers = model.mixture_layers()
    out = {"row": int(row), "aloneInItsBatch": True, "tokens": int(tokens.shape[1]),
           "realTokens": int((doc != 0).sum()), "ids": tokens[0].tolist(), "factors": {}}
    probs0 = None
    for f in factors:
        set_capacity(model, f, False, sink=True)
        layers[0].trace = True
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=fp16):
            model(tokens, doc, routing=True)
        st = layers[0].sink[0]
        probs = st["probs"].float().cpu()
        pairs = st["chosen"].cpu().tolist()
        if probs0 is None:
            probs0 = probs
            out["layer1"] = {"pairs": pairs,
                             "weights": [[round(float(w), 5) for w in ws] for ws in st["weights"].float().cpu()],
                             "probs": [[round(float(p), 5) for p in ps] for ps in probs],
                             "probsSameAtEveryFactor": True, "pairsSameAtEveryFactor": True}
        else:
            out["layer1"]["probsSameAtEveryFactor"] &= bool(torch.equal(probs, probs0))
            out["layer1"]["pairsSameAtEveryFactor"] &= pairs == out["layer1"]["pairs"]
        full = st["full_at_arrival"].cpu()
        out["factors"][fname(f)] = {
            "ceiling": st["C"], "assignments": st["assignments"],
            "arrived": [int(x) for x in st["arrived"].cpu()], "taken": [int(x) for x in st["taken"].cpu()],
            "dropped": [[int(not k) for k in ks] for ks in st["keep"].cpu().tolist()],
            "fullAtArrival": [[e for e in range(full.shape[1]) if full[t, e]] for t in range(full.shape[0])],
            "lostByLayer": ["".join(str(int(x)) for x in l.sink[0]["lost"].cpu()) for l in layers],
            "droppedByLayer": [int(l.sink[0]["dropped"]) for l in layers],
            "ceilingByLayer": [l.sink[0]["C"] for l in layers]}
    set_capacity(model, None)
    return out


# ------------------------------------------------------------------------------------------------ record
def sha256(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                return h.hexdigest()
            h.update(b)


def commit():
    try:
        git = lambda *a: subprocess.run(["git", "-C", ROOT, *a], capture_output=True, text=True).stdout.strip()
        return {"commit": git("rev-parse", "HEAD") or None,
                "modelPyClean": git("status", "--porcelain", "--", "training/tiny_moe/model.py") == "",
                "probeClean": git("status", "--porcelain", "--", "training/tiny_moe/probes/capacity.py") == ""}
    except OSError:
        return {"commit": None, "modelPyClean": None, "probeClean": None}


def cpu_name():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def environment(device):
    env = {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
           "logicalCpus": os.cpu_count(), "torchThreads": torch.get_num_threads()}
    if device.type == "cuda":
        env.update(card=torch.cuda.get_device_properties(device).name,
                   precision="fp16 autocast (routers float32), as the race's evaluation")
    else:
        env.update(card=None, cpu=cpu_name(), precision="float32")
    return env


def ckpt_record(path):
    state = torch.load(path, map_location="cpu", weights_only=False)
    rec = state.get("record") or {}
    extra = rec.get("extra") or {}
    return {"run": extra.get("run"), "job": extra.get("job"), "file": "final.pt", "sha256": sha256(path),
            "model": rec.get("model"), "seed": rec.get("seed"), "step": rec.get("step"), "total": rec.get("total"),
            "where": "the race's checkpoint (J2), outside git; named by its sha256"}


def data_record(folder):
    return {"split": "val", "sha256": {f"val.{k}.npy": sha256(os.path.join(folder, f"val.{k}.npy"))
                                       for k in ("tokens", "doc", "craft")},
            "where": "the race's rows, outside git; named by sha256"}


def race_check(race_result, none):
    """'none' against the race's recorded validation loss of the same run (result.json val_macro, val_loss)."""
    empty = {"race": None, "raceByCraft": None, "ours": none["loss"]["macro"], "oursByCraft": None, "diff": None,
             "diffByCraft": None, "exact": None, "agreesTo4": None, "file": None}
    if not race_result or not os.path.exists(race_result):
        return {**empty, "why": "no race result given"}
    with open(race_result) as f:
        r = json.load(f)
    ours = none["loss"]
    diff = ours["macro"] - r["val_macro"]
    by = {c: ours[c] - r["val_loss"][c] for c in ("scene", "draw", "tune")}
    return {"race": r["val_macro"], "raceByCraft": r["val_loss"], "ours": ours["macro"],
            "oursByCraft": {c: ours[c] for c in ("scene", "draw", "tune")}, "diff": diff, "diffByCraft": by,
            "exact": diff == 0 and all(v == 0 for v in by.values()),
            "agreesTo4": all(round(ours[c], 4) == round(r["val_loss"][c], 4) for c in by)
            and round(ours["macro"], 4) == round(r["val_macro"], 4),
            "file": os.path.relpath(race_result, ROOT) if os.path.abspath(race_result).startswith(ROOT) else
            os.path.basename(race_result), "why": None}


def settings_list(renorm):
    s = [("strict", f) for f in FACTORS]
    return s + ([("renormalised", f) for f in FACTORS if f is not None] if renorm else [])


def run(a):
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() and not a.cpu else "cpu")
    t0 = time.time()
    model = instrument(from_checkpoint(a.ckpt, device)).eval()
    arrays = split_arrays(a.data, "val")
    n = len(arrays[0]) if a.rows is None else min(a.rows, len(arrays[0]))
    rows = np.arange(n)
    ck = ckpt_record(a.ckpt)
    settings = {"factors": [fname(f) for f in FACTORS], "batch": a.batch, "rows": n, "order": "the split's order",
                "renormalised": bool(a.renorm), "sceneRow": a.scene_row, "seed": "torch.manual_seed(0); no sampling"}
    partial_path = os.path.join(a.out, "partial.json")
    part = {}
    if os.path.exists(partial_path):
        with open(partial_path) as f:
            old = json.load(f)
        if old.get("checkpointSha256") == ck["sha256"] and old.get("rows") == n and old.get("batch") == a.batch:
            part = old["done"]
            print(f"[capacity] resuming: {len(part)} settings already read", flush=True)
    passes = 0
    for kind, f in settings_list(a.renorm):
        key = f"{kind} {fname(f)}"
        if key in part:
            continue
        if a.max_passes is not None and passes >= a.max_passes:
            print(f"[capacity] stopped after {passes} pass(es) (--max-passes); run again to go on", flush=True)
            return None
        passes += 1
        t = time.time()
        res = read(model, arrays, rows, f, kind == "renormalised", a.batch, device)
        res["seconds"] = round(time.time() - t, 1)
        part[key] = res
        write_json({"checkpointSha256": ck["sha256"], "rows": n, "batch": a.batch, "done": part}, partial_path)
        print(f"[capacity] {key}: macro {res['loss']['macro']:.5f}, dropped {res['overall']['droppedShare']:.4f} "
              f"({res['seconds']:.0f}s)", flush=True)
    whole = n == len(arrays[0])
    rec = {"probe": "capacity", "what": "X19: the trained Troupe with an expert capacity (probes/capacity.py)",
           "madeUp": False, "wholeSplit": whole, "script": "training/tiny_moe/probes/capacity.py", **commit(),
           "checkpoint": ck, "data": data_record(a.data), "environment": environment(device), "settings": settings,
           "strict": {fname(f): part[f"strict {fname(f)}"] for f in FACTORS},
           "renormalised": {fname(f): part[f"renormalised {fname(f)}"] for f in FACTORS
                            if f is not None and f"renormalised {fname(f)}" in part}}
    rec["none"] = race_check(a.race_result, rec["strict"]["none"]) if whole else \
        {"race": None, "why": f"only {n} rows read (a test, not the reading)"}
    if a.scene_row is not None and a.scene_row < len(arrays[0]):
        rec["scene"] = scene(model, arrays, a.scene_row, FACTORS, device)
    rec["seconds"] = {**{k: v["seconds"] for k, v in part.items()}, "thisSession": round(time.time() - t0, 1)}
    rec["written"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    return rec


# ------------------------------------------------------------------------------------------------ toy records
def toy(out_dir):
    """Made-up records for builders (madeUp: true): a tiny Troupe with random weights (6 layers, 8 experts, d = 32) on
    the notebooks' ten validation rows (content/courses/tiny-moe/notebooks/data/val_rows.npz, in git; its row 9 is the
    split's row 12), in batches of 4 rows. Nothing in them is a result."""
    z = np.load(os.path.join(ROOT, "content", "courses", "tiny-moe", "notebooks", "data", "val_rows.npz"))
    arrays = tuple(np.asarray(z[k]) for k in ("tokens", "doc", "craft"))
    cpu = torch.device("cpu")
    for seed in (1, 2, 3):
        torch.manual_seed(seed)
        model = instrument(build("troupe", d=32, heads=4, hidden=16)).eval()
        rows = np.arange(len(arrays[0]))
        rec = {"probe": "capacity", "what": "MADE UP: a random tiny Troupe on the notebooks' ten rows, for builders only",
               "madeUp": True, "wholeSplit": False, "script": "training/tiny_moe/probes/capacity.py --toy",
               "commit": None, "modelPyClean": None,
               "checkpoint": {"run": f"toy-s{seed}", "file": None, "sha256": None, "model": "troupe", "seed": seed,
                              "step": 0, "total": 0, "where": "made up"},
               "data": {"split": "val_rows.npz (10 rows)", "sha256": {}, "where": "in git"},
               "environment": environment(cpu),
               "settings": {"factors": [fname(f) for f in FACTORS], "batch": 4, "rows": len(rows),
                            "order": "the file's order", "renormalised": True, "sceneRow": 9, "seed": seed},
               "strict": {fname(f): read(model, arrays, rows, f, False, 4, cpu) for f in FACTORS},
               "renormalised": {fname(f): read(model, arrays, rows, f, True, 4, cpu) for f in FACTORS if f is not None}}
        rec["none"] = {**race_check(None, rec["strict"]["none"]), "why": "made up"}
        rec["scene"] = {**scene(model, arrays, 9, FACTORS, cpu), "row": SCENE_ROW}
        write_json(rec, os.path.join(out_dir, f"troupe-s{seed}", "capacity.json"))


def write_json(obj, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, separators=(",", ":"))
        f.write("\n")
    os.replace(tmp, path)


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt")
    ap.add_argument("--data")
    ap.add_argument("--out", help="a folder: capacity.json (and partial.json while it runs) are written there")
    ap.add_argument("--race-result", default=None, help="the race run's result.json (val_macro, val_loss)")
    ap.add_argument("--rows", type=int, default=None, help="all 3,038 if unset (fewer: a test, never the reading)")
    ap.add_argument("--batch", type=int, default=BATCH)
    ap.add_argument("--scene-row", type=int, default=SCENE_ROW)
    ap.add_argument("--renorm", action="store_true", help="also the renormalised reading (four more passes)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--cpu", action="store_true", help="stay on the CPU even if a card is here")
    ap.add_argument("--toy", default=None, help="write made-up records into this folder and stop")
    ap.add_argument("--max-passes", type=int, default=None,
                    help="read at most this many missing passes, then stop (exit 3: more to do); one lock-hold each")
    return ap.parse_args(argv)


def main(argv=None):
    a = parse(argv)
    if a.toy:
        toy(a.toy)
        return 0
    rec = run(a)
    if rec is None:
        return 3
    write_json(rec, os.path.join(a.out, "capacity.json"))
    print(f"[capacity] wrote capacity.json; none vs race: "
          f"{json.dumps({k: rec['none'].get(k) for k in ('race', 'ours', 'diff', 'exact', 'agreesTo4')})}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
