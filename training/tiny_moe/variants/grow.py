"""Grow a mixture (X20): must a mixture start from nothing, or can it start from a trained ordinary model?

The grown Troupe is trained exactly as the race trained Troupe (the same rows in the same order, the same steps, rate,
warm-up, schedule, weight decay, rows a step, checks and compile setting) with ONE change: for the first half of the
steps every layer holds one ordinary gated feed-forward block of hidden 512, one expert wide, in place of its mixture.

    python3 grow.py --data DATA --out runs/grow-s1 --seed 1 --steps 11926 --rows 64 --lr 0.0012 --alpha 0.005 ...

Every flag is train.py's (--model is always troupe), plus --grow-at (default: half the steps) and --scene (the course's
followed scene, a JSON file with "ids"). One run, one folder, three parts:

  dense    train.py's loop trains model.py's dense kind with Troupe's expert size (Troupe's Config with
           feed_forward="dense": hidden 512), no balance loss (a dense model has none), and stops at --grow-at.
  growth   each layer's block is copied into that layer's eight experts and a fresh router is added. The eight
           experts are equal and the two routing weights add to 1, so at this moment the grown model computes what
           the dense one computes (test_grow.py: the outputs, and the validation loss just before and just after).
  troupe   train.py's loop resumes the grown checkpoint as model.py's Troupe, with Troupe's balance weight, to the end.

The two small decisions, one line each:
  Optimiser at growth: every expert takes a copy of its block's AdamW moments and the router starts with none (fresh).
  Schedule: one rate schedule over all the steps (warm-up once, at the start; the cosine goes on through the growth).
Why: a fresh AdamW start makes its first update about the full rate on every number at once (the bias correction
divides the first gradient by its own size), a jolt the dense block never had; with copied moments each expert's steps
go on at the size its block's were. One schedule means every row is read at the rate the race's Troupe read it.
It gets no tuning of its own: it inherits Troupe's settings, untuned.

The router starts as model.py starts every router, normal(0, 0.02), drawn from torch.Generator().manual_seed(seed),
layer 1 first. train.py is not edited: grow.py hands it the dense config through the two names it looks up when it
builds (train.CONFIGS and train.build, as train_variant.py does) and watches its loop through train.rate, which the loop
calls with the step number before every step; at the tracked steps it measures the experts and changes nothing.

Recorded in the run folder: growth.json (the validation loss just before and just after, the largest difference of the
outputs on 64 fixed validation rows), dense_at_growth.pt (the block's float32 weights at growth), track.jsonl (at growth,
at seven later steps and at the last: per layer the 28 pairwise cosine similarities of the eight experts' flattened
weights with their mean and minimum, each expert's cosine similarity to the block it was copied from, each expert's share
of the seats on 64 fixed validation rows and the largest share, a 12 x 12 thumbnail of each expert's first weight matrix
(all 48 experts at growth and at the end, layer 1's eight at the other steps); the followed scene's routes at growth and
at the end), and at the end grow.json, everything in one file with the training loss of the last step before growth and
the first after.
"""
import argparse, contextlib, copy, json, os, re, sys, time
from dataclasses import asdict, replace

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import fast  # noqa: E402
import model as M  # noqa: E402
import train  # noqa: E402
from evaluate import evaluate, split_arrays  # noqa: E402

DENSE = "grow_dense"
AFTER = (0.005, 0.017, 0.05, 0.17, 0.34, 0.5, 0.75)   # tracked steps: these shares of the steps after growth, and the last
PROBE_ROWS = 64                                       # validation rows 0-63: the fixed batch the loads are counted on
THUMB = 12
THUMB_SAY = ("w1, the gate (hidden unit x input number): rows 0-11 and columns 0-11 of each expert's [512, 256] matrix; "
             "the block's own w1 at growth")
SCENE_FILES = (os.path.join(HERE, "followed_scene.json"),
               os.path.join(HERE, "..", "..", "..", "content", "courses", "tiny-moe", "notebooks", "data", "scene_routes.json"))
MIN_PHASE_S = 120                                     # do not start the troupe part with less time than this left
DECISIONS = {
    "optimiser_at_growth": "every expert takes a copy of its block's AdamW moments (exp_avg, exp_avg_sq, step); the router "
                           "starts with none (fresh)",
    "schedule": "one rate schedule over all the steps: warm-up once at the start, the cosine goes on through the growth",
    "router_start": "normal(0, 0.02) as model.py starts a router, from torch.Generator().manual_seed(seed), layer 1 first",
    "balance": "none before growth (a dense model has no balance loss), Troupe's weight after",
    "tuning": "untuned: Troupe's settings",
}


def dense_config(cfg):
    """Troupe's config with one ordinary block in place of each mixture: the dense kind, hidden = one expert's."""
    return replace(cfg, name=DENSE, feed_forward="dense")


def build(name, **kw):
    if name == DENSE:
        return M.Troupe(replace(dense_config(M.CONFIGS["troupe"]), **kw))
    return M.build(name, **kw)


@contextlib.contextmanager
def patched(watch=None):
    """train.py with the dense config among its models and, if given, watch(model, step) before every step."""
    saved = train.CONFIGS, train.build, train.rate
    built = []

    def building(name, **kw):
        m = build(name, **kw)
        built.append(m)
        return m

    def rate(step, total, peak, warmup):
        if watch is not None:
            watch(built[-1], step)
        return saved[2](step, total, peak, warmup)

    train.CONFIGS = {**saved[0], DENSE: dense_config(M.CONFIGS["troupe"])}
    train.build, train.rate = building, rate
    try:
        yield built
    finally:
        train.CONFIGS, train.build, train.rate = saved


def parse(argv=None):
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--grow-at", type=int, default=None)
    ap.add_argument("--scene", default=None)
    own, rest = ap.parse_known_args(argv)
    if "--model" not in rest:
        rest = ["--model", "troupe"] + rest
    with patched():
        a = train.parse(rest)
    if a.model != "troupe":
        raise SystemExit("grow.py grows Troupe: --model troupe, or leave it out")
    a.grow_at, a.scene = own.grow_at, own.scene
    return a


def total_steps(a):
    return a.steps or int(np.ceil(a.tokens / (a.rows * train.WINDOW)))


def track_steps(total, grow_at):
    """The tracked steps after growth (the last is measured on the final model, after the loop)."""
    span = total - grow_at
    return sorted(s for s in {grow_at + max(1, round(f * span)) for f in AFTER} if s < total)


# ----------------------------------------------------------------------------------------- the growth
def opt_order(items):
    """Parameter names in the order train.optimiser lists them: matrices first, then the rest."""
    items = list(items)
    return [n for n, v in items if v.dim() >= 2] + [n for n, v in items if v.dim() < 2]


def grown_weights(dense_sd, cfg, seed):
    """model.py's Troupe state: each layer's block copied into its eight experts, a fresh router, the rest unchanged."""
    with torch.device("meta"):
        ref = M.Troupe(cfg).state_dict()                 # names, order and shapes; nothing drawn
    g = torch.Generator().manual_seed(seed)
    routers = [torch.empty(cfg.experts, cfg.d).normal_(0.0, cfg.std, generator=g) for _ in range(cfg.layers)]
    out, used = {}, set()
    for name, like in ref.items():
        e = re.fullmatch(r"blocks\.(\d+)\.ff\.experts\.\d+\.(w[123])\.weight", name)
        r = re.fullmatch(r"blocks\.(\d+)\.ff\.router\.weight", name)
        if r:
            src = routers[int(r[1])]
        else:
            key = f"blocks.{e[1]}.ff.{e[2]}.weight" if e else name
            src = dense_sd[key]
            used.add(key)
        if tuple(src.shape) != tuple(like.shape):
            raise ValueError(f"{name}: {tuple(src.shape)} is not {tuple(like.shape)}")
        out[name] = src.detach().clone().float()
    if set(dense_sd) - used:
        raise ValueError(f"dense weights left unused: {sorted(set(dense_sd) - used)}")
    return out


def grown_optimiser(dense_opt, dense_sd, troupe_sd):
    """AdamW state for the grown model: each expert a copy of its block's moments; the router has none (fresh)."""
    dn, tn = opt_order(dense_sd.items()), opt_order(troupe_sd.items())
    di = {n: i for i, n in enumerate(dn)}
    state = {}
    for j, n in enumerate(tn):
        if ".ff.router." in n:
            continue
        s = dense_opt["state"].get(di[re.sub(r"\.ff\.experts\.\d+\.", ".ff.", n)])
        if s is not None:
            state[j] = {k: v.clone() if torch.is_tensor(v) else v for k, v in s.items()}
    groups = dense_opt["param_groups"]
    n_mat = sum(1 for v in troupe_sd.values() if v.dim() >= 2)
    if len(groups) != 2 or len(groups[0]["params"]) + len(groups[1]["params"]) != len(dn):
        raise ValueError("the dense optimiser is not train.optimiser's two groups")
    new = [{**groups[0], "params": list(range(n_mat))}, {**groups[1], "params": list(range(n_mat, len(tn)))}]
    for g in new:
        g.pop("param_names", None)
    return {"state": state, "param_groups": new}


def grown_checkpoint(dense_state, seed):
    """A train.py checkpoint of the dense model at the growth step -> the grown Troupe's, ready for train.py to resume."""
    cfg = replace(M.Config(**dense_state["config"]), name="troupe", feed_forward="mixture")
    weights = grown_weights(dense_state["model"], cfg, seed)
    return {**dense_state, "config": asdict(cfg), "model": weights,
            "opt": grown_optimiser(dense_state["opt"], dense_state["model"], weights),
            "grown": {"step": dense_state["step"], "seed": seed, **DECISIONS}}


# ----------------------------------------------------------------------------------------- measuring
def scene_ids(path):
    for p in ([path] if path else SCENE_FILES):
        if p and os.path.exists(p):
            with open(p) as f:
                return json.load(f)["ids"]
    return None


class Probe:
    """The fixed inputs: validation rows 0-63 (packed, with their documents) and the followed scene (one document)."""

    def __init__(self, data, device, scene=None):
        tok, doc, _ = split_arrays(data, "val")
        n = min(PROBE_ROWS, len(tok))
        self.rows = n
        self.tokens = torch.from_numpy(np.asarray(tok[:n], dtype=np.int64)).to(device)
        self.doc = torch.from_numpy(np.asarray(doc[:n], dtype=np.int64)).to(device)
        self.scene = torch.tensor([scene], dtype=torch.int64, device=device) if scene else None


def flat(w1, w3, w2):
    return torch.cat([w1.reshape(-1), w3.reshape(-1), w2.reshape(-1)]).double()


def block_vectors(dense_sd, layers, device):
    """Each layer's dense block, flattened as an expert is (w1, w3, w2), from the weights kept at growth."""
    return [flat(*(dense_sd[f"blocks.{l}.ff.{w}.weight"].to(device) for w in ("w1", "w3", "w2"))) for l in range(layers)]


def r6(x):
    return round(float(x), 6)


def thumb(w):
    return [[round(float(v), 5) for v in row] for row in w[:THUMB, :THUMB].tolist()]


@torch.no_grad()
def unit_rows(layer):
    """One mixture layer's experts as unit vectors, each flattened as (w1, w3, w2), float64: [experts, numbers]."""
    V = torch.stack([flat(e.w1.weight, e.w3.weight, e.w2.weight) for e in layer.experts])
    return V / V.norm(dim=1, keepdim=True)


def likeness(U):
    """The pairwise cosine similarities of the experts (28 pairs for 8, in the order (0,1), (0,2), ..., (6,7))."""
    iu = torch.triu_indices(U.shape[0], U.shape[0], 1)
    pairs = (U @ U.T)[iu[0], iu[1]]
    return {"mean": r6(pairs.mean()), "min": r6(pairs.min()), "pairs": [r6(x) for x in pairs.tolist()]}


@torch.no_grad()
def measure(model, step, probe, block, all_thumbs=False, routes=False):
    """How alike the experts are, how far each is from its block, their loads on the fixed rows, thumbnails, routes."""
    layers = model.mixture_layers()
    E = len(layers[0].experts)
    alike, to_block = [], []
    for l, layer in enumerate(layers):
        U = unit_rows(layer)
        alike.append(likeness(U))
        b = block[l].to(U.device)
        to_block.append([r6(x) for x in (U @ (b / b.norm())).tolist()])
    with torch.autocast(device_type=probe.tokens.device.type, enabled=False):
        _, _, rr = model(probe.tokens, probe.doc, routing=True)
    real = (probe.doc != 0)[..., None]
    loads = []
    for r in rr:
        seats = (F.one_hot(r["chosen"], E).sum(2).double() * real).sum((0, 1))
        loads.append((seats / seats.sum()).tolist())
    shown = list(range(len(layers))) if all_thumbs else [0]
    out = {"step": step, "likeness": alike, "to_block": to_block,
           "loads": [[r6(x) for x in f] for f in loads], "busiest": [r6(max(f)) for f in loads],
           "thumbs": {"layers": shown, "w1": [[thumb(e.w1.weight) for e in layers[l].experts] for l in shown]}}
    if routes:
        out["routes"] = scene_routes(model, probe)
    return out


@torch.no_grad()
def scene_routes(model, probe):
    """The followed scene as one document: both chosen experts (first place first) and both weights, every token and layer."""
    if probe.scene is None:
        return None
    if int(probe.scene.max()) >= model.cfg.vocab:
        return {"skipped": "the scene's ids do not fit this model's vocabulary"}
    with torch.autocast(device_type=probe.scene.device.type, enabled=False):
        _, _, rr = model(probe.scene, None, routing=True)
    T = probe.scene.shape[1]
    return {"tokens": T, "ids": probe.scene[0].tolist(),
            "pairs": [[rr[l]["chosen"][0, t].tolist() for l in range(len(rr))] for t in range(T)],
            "weights": [[[round(w, 5) for w in rr[l]["weights"][0, t].tolist()] for l in range(len(rr))] for t in range(T)]}


def append_track(out, entry):
    with open(os.path.join(out, "track.jsonl"), "a") as f:
        f.write(json.dumps(entry) + "\n")


def read_track(out):
    """By step; a step measured twice (a session ended between checkpoints) counts once, the later line."""
    p = os.path.join(out, "track.jsonl")
    seen = {}
    if os.path.exists(p):
        with open(p) as f:
            for line in f:
                e = json.loads(line)
                seen[e["step"]] = e
    return [seen[k] for k in sorted(seen)]


def write_json(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, separators=(",", ":"))
    os.replace(tmp, path)


# ----------------------------------------------------------------------------------------- the run
def phase_of(out):
    """done, broken, dense (no checkpoint, or a dense one) or troupe (a grown one): read from the files alone."""
    if os.path.exists(os.path.join(out, "final.json")):
        return "done"
    sp = os.path.join(out, "stopped.json")
    if os.path.exists(sp):
        with open(sp) as f:
            if json.load(f).get("stopped") == "broken":
                return "broken"
    ck = os.path.join(out, "ckpt.pt")
    if not os.path.exists(ck):
        return "dense"
    cfg = torch.load(ck, map_location="cpu", weights_only=False, mmap=True)["config"]
    return "dense" if cfg["feed_forward"] == "dense" else "troupe"


def phase_args(a, phase, stop_at, time_left):
    b = copy.copy(a)
    extra = {**json.loads(a.extra), "phase": phase, "grow_at": a.grow_at}
    b.extra, b.stop_at, b.time_limit, b.resume = json.dumps(extra), stop_at, time_left, None
    if phase == "dense":
        b.model, b.alpha, b.drop_ckpt, b.final_f16, b.keep_steps = DENSE, 0.0, False, False, None
    return b


def dense_phase(a, stop_at, time_left=None):
    with patched():
        return train.train(phase_args(a, "dense", stop_at, time_left))


def grow_now(a):
    """Dense checkpoint at the growth step -> measurements, growth.json, then the grown checkpoint in its place."""
    t0 = time.time()
    G = a.grow_at
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fp16 = a.precision == "fp16" and device.type == "cuda"
    ck = os.path.join(a.out, "ckpt.pt")
    dense_state = torch.load(ck, map_location="cpu", weights_only=False)
    if dense_state["step"] != G or dense_state["config"]["feed_forward"] != "dense":
        raise SystemExit(f"growth needs the dense checkpoint at step {G}")
    grown_state = grown_checkpoint(dense_state, a.seed)
    dense = M.Troupe(M.Config(**dense_state["config"]))
    dense.load_state_dict(dense_state["model"])
    grown = M.Troupe(M.Config(**grown_state["config"]))
    grown.load_state_dict(grown_state["model"])
    fast.use(grown, a.design)                                     # as the troupe part computes it
    dense, grown = dense.to(device), grown.to(device)
    val = split_arrays(a.data, "val")
    before = evaluate(dense, val, a.eval_rows, a.rows, device, fp16=fp16)
    after = evaluate(grown, val, a.eval_rows, a.rows, device, fp16=fp16)
    probe = Probe(a.data, device, scene_ids(a.scene))
    with torch.no_grad(), torch.autocast(device_type=device.type, enabled=False):
        diff = (dense(probe.tokens, probe.doc)[0] - grown(probe.tokens, probe.doc)[0]).abs().max().item()
    block = block_vectors(dense_state["model"], grown.cfg.layers, device)
    train.save_atomic({"config": dense_state["config"], "step": G, "seed": a.seed, "model": dense_state["model"]},
                      os.path.join(a.out, "dense_at_growth.pt"))
    entry = measure(grown, G, probe, block, all_thumbs=True, routes=True)
    entry["block_thumbs"] = [thumb(dense.blocks[l].ff.w1.weight) for l in range(grown.cfg.layers)]
    append_track(a.out, entry)
    keep = lambda r: {"macro": r["macro"], "loss": r["loss"], "rows": r["rows"], "fp16": r["fp16"],
                      **({"busiest": r["routing"]["busiest"], "silent": r["routing"]["silent"]} if "routing" in r else {})}
    write_json({"step": G, "val_before": keep(before), "val_after": keep(after),
                "train_ce_last_before": float(dense_state["trace"]["ce"][G - 1]),
                "val_macro_difference": after["macro"] - before["macro"],
                "max_abs_logit_difference": diff,
                "logits_on": f"validation rows 0-{probe.rows - 1}, float32, the dense model and the grown one",
                "val_on": "the whole validation split, as train.py's checks read it" if a.eval_rows is None
                else f"the first {a.eval_rows} validation rows", "decisions": DECISIONS,
                "device": device.type, "seconds": time.time() - t0}, os.path.join(a.out, "growth.json"))
    train.save_atomic(grown_state, ck)                            # the switch: from here on the run is Troupe
    print(f"[grow] step {G}: grown. val macro {before['macro']:.5f} -> {after['macro']:.5f}, "
          f"largest output difference {diff:.2e}", flush=True)


class Watcher:
    """Called by train.py's loop (through train.rate) before every step of the troupe part; measures at tracked steps."""

    def __init__(self, a, tracked):
        self.a, self.tracked, self.probe, self.block = a, set(tracked), None, None

    def ready(self, model):
        if self.probe is None:
            device = next(model.parameters()).device
            self.probe = Probe(self.a.data, device, scene_ids(self.a.scene))
            sd = torch.load(os.path.join(self.a.out, "dense_at_growth.pt"), map_location="cpu", weights_only=False)["model"]
            self.block = block_vectors(sd, model.cfg.layers, device)
        return self.probe, self.block

    def __call__(self, model, step):
        if step in self.tracked:
            probe, block = self.ready(model)
            append_track(self.a.out, measure(model, step, probe, block))


def troupe_phase(a, total, time_left=None):
    watcher = Watcher(a, track_steps(total, a.grow_at))
    if a.compile:
        torch._dynamo.reset()                                     # compiled afresh, as in a new process
    with patched(watch=watcher):
        rec, model, trace = train.train(phase_args(a, "troupe", a.stop_at, time_left))
    return rec, model, trace, watcher


def finish(a, total, model, trace, watcher):
    """grow.json: everything in one file. trace None: rebuilt from final.pt (the session ended right after the loop)."""
    G = a.grow_at
    probe, block = watcher.ready(model)
    append_track(a.out, measure(model, total, probe, block, all_thumbs=True, routes=True))
    track = read_track(a.out)
    with open(os.path.join(a.out, "growth.json")) as f:
        growth = json.load(f)
    first_after = float(trace["ce"][G]) if trace is not None else None
    routes = {"at_growth": next((e.get("routes") for e in track if e["step"] == G), None),
              "end": next((e.get("routes") for e in track if e["step"] == total), None)}
    rec = {"grow_at": G, "total": total, "decisions": DECISIONS, "growth": growth,
           "train_ce": {"last_before": growth["train_ce_last_before"], "first_after": first_after,
                        "say": f"cross-entropy of the batch of step {G - 1} (the dense model's last update) and of step {G} "
                               "(the grown model's first); two different batches"},
           "tracked_steps": [e["step"] for e in track], "thumbnail": THUMB_SAY,
           "probe": f"validation rows 0-{probe.rows - 1} (loads: each expert's share of the seats, real tokens only)",
           "similarity": "cosine of the flattened weights (w1, w3, w2) in float64: 28 pairs per layer; to_block: each "
                         "expert against its layer's block at growth (dense_at_growth.pt)",
           "track": [{k: v for k, v in e.items() if k != "routes"} for e in track], "routes": routes}
    write_json(rec, os.path.join(a.out, "grow.json"))
    return rec


def run(argv=None):
    t0 = time.time()
    a = parse(argv)
    total = total_steps(a)
    a.grow_at = a.grow_at or total // 2
    if not 0 < a.grow_at < total:
        raise SystemExit(f"--grow-at must be inside the run (1 to {total - 1})")
    os.makedirs(a.out, exist_ok=True)
    if a.data == "synthetic":
        a.data = train.make_synthetic(os.path.join(a.out, "synthetic-data"))
    left = lambda: None if a.time_limit is None else a.time_limit - (time.time() - t0)
    state = phase_of(a.out)
    print(f"[grow] {a.out}: {state}, growth at step {a.grow_at} of {total}", flush=True)
    if state == "done" and not os.path.exists(os.path.join(a.out, "grow.json")):
        final = M.from_checkpoint(os.path.join(a.out, "final.pt"), "cuda" if torch.cuda.is_available() else "cpu")
        finish(a, total, fast.use(final, a.design), None, Watcher(a, ()))
    if state in ("done", "broken"):
        return state
    if state == "dense":
        stop = a.grow_at if a.stop_at is None else min(a.stop_at, a.grow_at)
        rec, _, _ = dense_phase(a, stop, left())
        if rec["stopped"] == "broken" or rec["step"] < a.grow_at:
            return rec["stopped"]
        grow_now(a)
        if (a.stop_at is not None and a.stop_at <= a.grow_at) or (left() is not None and left() < MIN_PHASE_S):
            return "grown"
    rec, model, trace, watcher = troupe_phase(a, total, left())
    if rec["step"] == total:
        finish(a, total, model, trace, watcher)
    return rec["stopped"]


if __name__ == "__main__":
    print(json.dumps({"stopped": run()}))
