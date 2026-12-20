"""What every probe shares: one pass over rows with switches in the mixture layers, and the record.

A probe never reads the test split: the race reads it once (race_result.py). Validation rows are where
probes measure; training rows are where a table is learned before it is tried on validation rows.

The layer here is model.py's MixtureLayer with three switches, all off unless a probe sets them:

    keep     [tokens, 2] True/False: a seat set to False adds nothing, and the token's other seat keeps its
             own weight (the same rule as model.py's send_home); X11's control removes random seats this way
    banned   an expert number: the router may not choose it and chooses again from the other seven
    norms    keep the length of every seat's part, |weight x expert output|, for X11's control

Numbering in every file the probes write: layers 1 to 6 (model.blocks[0] is layer 1), experts 0 to 7.
"""
import hashlib
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from evaluate import split_arrays  # noqa: E402
from model import MixtureLayer, balance_loss, from_checkpoint, token_losses, wide  # noqa: E402

CRAFTS = {1: "scene", 2: "draw", 3: "tune"}
LETTERS = {chr(ord("A") + i): 42 + i for i in range(7)}   # A to G: one token each, the same id in every craft
NOT_A_RESULT = "TEST OF THE CODE on a checkpoint that is not a race run: these numbers are not results"


class ProbeMixture(MixtureLayer):
    """model.py's loop with the three switches above. With all three off it is MixtureLayer exactly."""
    keep = None
    banned = None
    norms = False

    def route(self, x, ids=None):
        if self.banned is None:
            return super().route(x, ids)
        with torch.autocast(device_type=x.device.type, enabled=False):
            probs = F.softmax(self.router(wide(x.reshape(-1, x.shape[-1]))), dim=-1)
            allowed = probs.clone()
            allowed[:, self.banned] = -1.0                          # chances are never below 0: never chosen
            _, chosen = torch.sort(allowed, dim=-1, descending=True, stable=True)
            chosen = chosen[:, :self.awake]
            top_p = probs.gather(-1, chosen)
            weights = top_p / top_p.sum(-1, keepdim=True)
        return probs, chosen, weights

    def forward(self, x, ids=None, real=None):
        B, T, d = x.shape
        probs, chosen, weights = self.route(x, ids)
        mix = weights if self.keep is None else weights * self.keep.to(weights.dtype)
        flat = x.reshape(-1, d)
        out = torch.zeros_like(wide(flat))
        self.seat_norms = torch.zeros_like(weights) if self.norms else None
        for e, expert in enumerate(self.experts):
            token, seat = torch.where(chosen == e)
            if token.numel() == 0 or e in self.removed:
                continue
            y = expert(flat[token]) * mix[token, seat, None]
            if self.norms:
                self.seat_norms[token, seat] = wide(y).norm(dim=-1)
            out.index_add_(0, token, y.to(out.dtype))
        if real is None:
            real = torch.ones(B * T, dtype=torch.bool, device=x.device)
        balance, f = balance_loss(probs, chosen, real)
        routing = {"chosen": chosen.view(B, T, -1), "weights": weights.view(B, T, -1),
                   "probs": probs.view(B, T, -1), "balance": balance, "f": f}
        return out.view(B, T, d), routing


def instrument(model):
    """Give every mixture layer the switches (parameters untouched). Returns the model."""
    for layer in model.mixture_layers():
        layer.__class__ = ProbeMixture
    return model


def clear(model):
    for layer in model.mixture_layers():
        layer.keep, layer.banned, layer.norms = None, None, False
        layer.removed = set()
        layer.table = None


def load(ckpt, device):
    model = instrument(from_checkpoint(ckpt, device))
    model.eval()
    return model


def doc_positions(doc):
    """Each token's place inside its own document, from 0 (the tag). doc: [rows, T] numbers, 0 = padding."""
    doc = np.asarray(doc)
    T = doc.shape[1]
    start = np.ones_like(doc, dtype=bool)
    start[:, 1:] = doc[:, 1:] != doc[:, :-1]
    idx = np.where(start, np.arange(T)[None, :], 0)
    return np.arange(T)[None, :] - np.maximum.accumulate(idx, axis=1)


@torch.no_grad()
def sweep(model, arrays, rows, batch=64, device=None, fp16=None, routes=False, norms=False, weights=False,
          id_probs=False, before=None):
    """One pass over rows (an index array) of (tokens, doc, craft).

    Returns the loss sum and count per craft (index = craft), and if asked: every token's chosen experts
    [rows, T, layers, 2] (uint8), every seat's |part| and weight [rows, T, layers, 2], and per token id the sum of the
    8 chances and the count over real tokens [layers, vocab, experts]. before(i, j) is called before the
    batch of rows[i:j], for probes that set switches per batch."""
    device = device or next(model.parameters()).device
    fp16 = (device.type == "cuda") if fp16 is None else fp16
    layers = model.mixture_layers()
    rows = np.asarray(rows)
    n, T = len(rows), arrays[0].shape[1]
    out = {"loss_sum": np.zeros(4), "count": np.zeros(4)}
    if routes:
        out["chosen"] = np.zeros((n, T, len(layers), layers[0].awake), dtype=np.uint8)
    if norms:
        out["norms"] = np.zeros((n, T, len(layers), layers[0].awake), dtype=np.float32)
        for layer in layers:
            layer.norms = True
    if weights:
        out["weights"] = np.zeros((n, T, len(layers), layers[0].awake), dtype=np.float32)
    if id_probs:
        V, E = model.cfg.vocab, len(layers[0].experts)
        out["id_probs"] = torch.zeros(len(layers), V, E, dtype=torch.float64, device=device)
        out["id_count"] = torch.zeros(V, dtype=torch.float64, device=device)
    for i in range(0, n, batch):
        j = min(i + batch, n)
        idx = rows[i:j]
        tokens, doc, craft = (torch.from_numpy(np.asarray(a[idx], dtype=np.int64)).to(device) for a in arrays)
        if before is not None:
            before(i, j)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=fp16):
            logits, _, rs = model(tokens, doc, routing=True)
        losses, has = token_losses(logits, tokens, doc)
        c = craft[:, :-1]
        for k in CRAFTS:
            sel = has & (c == k)
            out["loss_sum"][k] += float(losses[sel].double().sum())
            out["count"][k] += float(sel.sum())
        rs = [r for r in rs if r is not None]
        if routes:
            out["chosen"][i:j] = torch.stack([r["chosen"] for r in rs], 2).to(torch.uint8).cpu().numpy()
        if norms:
            out["norms"][i:j] = torch.stack([l.seat_norms.view(j - i, T, -1) for l in layers], 2).float().cpu().numpy()
        if weights:
            out["weights"][i:j] = torch.stack([r["weights"] for r in rs], 2).float().cpu().numpy()
        if id_probs:
            real = (doc != 0).reshape(-1)
            flat_ids = tokens.reshape(-1)[real]
            out["id_count"].index_add_(0, flat_ids, torch.ones_like(flat_ids, dtype=torch.float64))
            for l, r in enumerate(rs):
                out["id_probs"][l].index_add_(0, flat_ids, r["probs"].reshape(-1, r["probs"].shape[-1])[real].double())
    if norms:
        for layer in layers:
            layer.norms = False
            layer.seat_norms = None
    if id_probs:
        out["id_probs"] = out["id_probs"].cpu().numpy()
        out["id_count"] = out["id_count"].cpu().numpy()
    return out


def losses(res):
    """{craft: mean loss}, and the macro loss: the plain mean of the three crafts' means (SPEC section 4)."""
    per = {CRAFTS[k]: res["loss_sum"][k] / res["count"][k] for k in CRAFTS if res["count"][k] > 0}
    return {"loss": per, "macro": float(np.mean(list(per.values())))}


# ------------------------------------------------------------------------------------------- record
def sha256(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                return h.hexdigest()
            h.update(b)


def commit():
    """The code's commit: from the job's MANIFEST.json if this is a bundled copy, else from git."""
    for manifest in (os.path.join(os.path.dirname(HERE), "MANIFEST.json"), os.path.join(HERE, "MANIFEST.json")):
        if os.path.exists(manifest):
            with open(manifest) as f:
                return json.load(f).get("commit", "unknown")
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=HERE, capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "."], cwd=HERE, capture_output=True, text=True).stdout
        return sha + ("+dirty" if dirty.strip() else "") if sha else "unknown"
    except OSError:
        return "unknown"


def checkpoint_info(ckpt):
    """Which run a checkpoint is, from the record train.py stores in final.pt; and whether it counts."""
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    rec = state.get("record") or {}
    extra = rec.get("extra") or {}
    race = extra.get("job") == "moe-j2-race" and rec.get("step") == rec.get("total") and not rec.get("broken")
    return {"path": os.path.abspath(ckpt), "sha256": sha256(ckpt), "model": rec.get("model"), "seed": rec.get("seed"),
            "step": rec.get("step"), "total": rec.get("total"), "run": extra.get("run"), "job": extra.get("job"),
            "commit": rec.get("commit"), "race_run": bool(race),
            "status": "race checkpoint (J2), the last step" if race else NOT_A_RESULT}


_HASHES = {}


def data_record(folder, splits=("val",)):
    """sha256 of the row files a probe read, and of the alphabet. Never the test split."""
    names = [f"{s}.{k}.npy" for s in splits for k in ("tokens", "doc", "craft")]
    names += [n for n in ("meta.json", "vocab.json") if os.path.exists(os.path.join(folder, n))]
    out = {}
    for n in names:
        key = os.path.join(folder, n)
        if key not in _HASHES:
            _HASHES[key] = sha256(key)
        out[n] = _HASHES[key]
    return {"folder": os.path.abspath(folder), "sha256": out}


def environment(device):
    env = {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
           "host": platform.node(), "cpus": os.cpu_count()}
    if device.type == "cuda":
        p = torch.cuda.get_device_properties(device)
        env["card"] = {"name": p.name, "memory_gb": round(p.total_memory / 2**30, 2),
                       "visible": os.environ.get("CUDA_VISIBLE_DEVICES")}
    else:
        env["card"] = {"name": "cpu"}
    return env


def record(probe, ckpt_info, data, device, settings, seconds, **body):
    return {"probe": probe, "status": ckpt_info["status"], "checkpoint": ckpt_info, "seed": ckpt_info["seed"],
            "commit": commit(), "data": data, "environment": environment(device), "settings": settings,
            "seconds": round(seconds, 1), "written": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **body}


def val_rows(arrays, limit=None):
    n = len(arrays[0])
    return np.arange(n if limit is None else min(limit, n))


def open_split(folder, split):
    if split == "test":
        raise SystemExit("the probes never read the test split: the race reads it once (race_result.py)")
    return split_arrays(folder, split)


def write_json(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    os.replace(tmp, path)
