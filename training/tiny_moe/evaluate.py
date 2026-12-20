"""Held-out losses per craft, the macro loss, and how the routers share the work.

    python3 evaluate.py --ckpt runs/troupe-s1/final.pt --data DATA --split val --out val.json

Loss: position t is scored when t + 1 is in the same document, and charged to craft[t], the craft
doing the predicting (SPEC section 3). Macro loss = the plain mean of the three crafts' mean losses.
Routing: per layer, each expert's share of all seats (f_i, over real tokens only), the balance
8 * sum f_i p_i, the busiest expert's share and the number of silent experts (under 0.1% of the
seats), and the same split by the craft of the token being processed. The balance number is 1 for
even work but also whenever the probabilities are flat, so it is never read alone (ADR 0120).
"""
import argparse, json, os, sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import from_checkpoint, token_losses  # noqa: E402

CRAFTS = {1: "scene", 2: "draw", 3: "tune"}
SILENT = 0.001   # an expert with under 0.1% of the seats is silent (the balance number alone can read 1 for uneven work)


def split_arrays(folder, split):
    """The three row files of a split, memory-mapped (nothing is read until a row is used)."""
    load = lambda kind: np.load(os.path.join(folder, f"{split}.{kind}.npy"), mmap_mode="r")
    return load("tokens"), load("doc"), load("craft")


def to_device(arrays, idx, device):
    """Rows idx of (tokens, doc, craft) as int64 tensors on the device."""
    out = []
    for a in arrays:
        t = torch.from_numpy(np.asarray(a[idx], dtype=np.int64))
        out.append(t.pin_memory().to(device, non_blocking=True) if device.type == "cuda" else t)
    return out


@torch.no_grad()
def evaluate(model, arrays, rows=None, batch=64, device=None, fp16=None):
    """Losses and routing over the first `rows` rows of a split (all of them if None)."""
    device = device or next(model.parameters()).device
    fp16 = (device.type == "cuda") if fp16 is None else fp16
    was_training = model.training
    model.eval()
    n = len(arrays[0]) if rows is None else min(rows, len(arrays[0]))
    loss_sum = torch.zeros(4, dtype=torch.float64, device=device)   # index = craft
    count = torch.zeros(4, dtype=torch.float64, device=device)
    seats = probs_sum = None
    seats_by_craft = real_by_craft = None
    real_total = torch.zeros((), dtype=torch.float64, device=device)
    for i in range(0, n, batch):
        tokens, doc, craft = to_device(arrays, np.arange(i, min(i + batch, n)), device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=fp16):
            logits, _, routes = model(tokens, doc, routing=True)
        losses, has = token_losses(logits, tokens, doc)
        c = craft[:, :-1]
        for k in CRAFTS:
            sel = has & (c == k)
            loss_sum[k] += losses[sel].double().sum()
            count[k] += sel.sum()
        real = doc != 0
        real_total += real.sum()
        routes = [r for r in routes if r is not None]
        if routes:
            L, E = len(routes), routes[0]["probs"].shape[-1]
            if seats is None:
                seats = torch.zeros(L, E, dtype=torch.float64, device=device)
                probs_sum = torch.zeros(L, E, dtype=torch.float64, device=device)
                seats_by_craft = torch.zeros(L, 4, E, dtype=torch.float64, device=device)
                real_by_craft = torch.zeros(4, dtype=torch.float64, device=device)
            for k in CRAFTS:
                real_by_craft[k] += (real & (craft == k)).sum()
            for l, r in enumerate(routes):
                hot = F.one_hot(r["chosen"], E).sum(2).double()            # [B, T, E]: seats taken
                seats[l] += (hot * real[..., None]).sum((0, 1))
                probs_sum[l] += (r["probs"].double() * real[..., None]).sum((0, 1))
                for k in CRAFTS:
                    seats_by_craft[l, k] += (hot * (real & (craft == k))[..., None]).sum((0, 1))
    model.train(was_training)

    per_craft = {CRAFTS[k]: (loss_sum[k] / count[k]).item() for k in CRAFTS if count[k] > 0}
    out = {"rows": n, "loss": per_craft,
           "macro": float(np.mean(list(per_craft.values()))) if per_craft else float("nan"),
           "token_mean": (loss_sum.sum() / count.sum().clamp(min=1)).item(),
           "targets": {CRAFTS[k]: int(count[k].item()) for k in CRAFTS}, "real_tokens": int(real_total.item()),
           "fp16": bool(fp16)}
    if seats is not None:
        k_awake = seats[0].sum() / real_total                              # seats per real token (2)
        f = seats / seats.sum(1, keepdim=True)
        p = probs_sum / real_total
        by_craft = {CRAFTS[k]: seats_by_craft[:, k] / seats_by_craft[:, k].sum(1, keepdim=True).clamp(min=1e-12)
                    for k in CRAFTS if real_by_craft[k] > 0}
        out["routing"] = {
            "f": f.tolist(),                                              # [layer][expert], each row sums to 1
            "balance": (f.shape[1] * (f * p).sum(1)).tolist(),            # 1 = even work, but not only then
            "busiest": f.max(1).values.tolist(),                          # the busiest expert's share; even = 1/8
            "silent": (f < SILENT).sum(1).tolist(),                       # experts with under 0.1% of the seats
            "f_by_craft": {c: v.tolist() for c, v in by_craft.items()},
            "busiest_by_craft": {c: v.max(1).values.tolist() for c, v in by_craft.items()},
            "silent_by_craft": {c: (v < SILENT).sum(1).tolist() for c, v in by_craft.items()},
            "seats_per_token": k_awake.item()}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True, help="folder with {split}.tokens.npy, .doc.npy, .craft.npy")
    ap.add_argument("--split", default="val")
    ap.add_argument("--rows", type=int, default=None)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--fp32", action="store_true", help="no fp16 autocast, even on a GPU")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = from_checkpoint(a.ckpt, device)
    res = evaluate(model, split_arrays(a.data, a.split), a.rows, a.batch, device, fp16=False if a.fp32 else None)
    res.update(ckpt=os.path.abspath(a.ckpt), split=a.split)
    text = json.dumps(res, indent=1)
    if a.out:
        with open(a.out, "w") as f:
            f.write(text)
    print(json.dumps({k: res[k] for k in ("loss", "macro", "rows")}))


if __name__ == "__main__":
    main()
