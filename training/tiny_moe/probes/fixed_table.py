"""X14, fire the router (the recorded part): replace one layer's router by a table of token ids.

The table is the layer's own average chances for each token id, learned on training rows: for id i, the
mean of the 8 chances over every real position of id i in those rows (an id never seen there gets the
layer's average over all ids). model.py's table hook then gives every token of that id the table's top 2
and the table's two weights, whatever the context. Measured on validation rows:

    loss      with the table in one layer (each of the 6), in layers 1 to 3 together (DeepSeek-V4's hash
              layers), and in all 6; every craft and the macro loss
    baseline  the same table with no token information: every id gets the layer's average chances, so every
              token gets the same pair. This is the right baseline for "the token id alone": the same rule,
              the same training rows, minus the id. (A share that skipped it would credit the id with the
              part of routing that is just "most tokens go to the busy pair".)
    routing   how often the table's pair is the router's pair (both experts), and the share of seats in
              common, for the table, the baseline, and the best any table of ids could do on held-out rows
              (each id's most frequent pair in the training rows)

    share of routing the id explains = (table - baseline) / (1 - baseline), on held-out validation rows.
    loss the id recovers = (baseline loss - table loss) / (baseline loss - loss with the router).
"""
import numpy as np
import torch

from sweep import losses, sweep


def tables(id_probs, id_count):
    """Average chances per id [layers, vocab, experts], and each layer's average over all ids [layers, experts]."""
    overall = id_probs.sum(1) / max(id_count.sum(), 1)
    seen = id_count > 0
    tab = np.where(seen[None, :, None], id_probs / np.maximum(id_count, 1)[None, :, None], overall[:, None, :])
    return tab, overall


def top_pair(probs, k=2):
    """The k largest, ties to the lower expert (model.choose's rule), as a sorted pair."""
    order = np.argsort(-probs, axis=-1, kind="stable")[..., :k]
    return np.sort(order, axis=-1)


def agreement(pred, actual, real):
    """pred, actual [rows, T, 2] sorted pairs. Both experts the same, and the share of seats in common."""
    a = np.sort(actual, axis=-1)
    both = (pred == a).all(-1)[real]
    common = ((pred[..., :, None] == a[..., None, :]).any(-1).sum(-1) / a.shape[-1])[real]
    return {"same_pair": float(both.mean()), "seats_in_common": float(common.mean())}


def best_pairs(train_chosen, train_tokens, train_doc, vocab, experts):
    """Each id's most frequent pair in the training rows (ties: the lower pair number); unseen ids: the
    most frequent pair of all."""
    real = train_doc != 0
    a = np.sort(train_chosen, axis=-1)[real].astype(np.int64)
    pair = a[:, 0] * experts + a[:, 1]
    ids = train_tokens[real].astype(np.int64)
    counts = np.zeros((vocab, experts * experts), dtype=np.int64)
    np.add.at(counts, (ids, pair), 1)
    top = np.argmax(counts, axis=1)
    top[counts.sum(1) == 0] = np.argmax(counts.sum(0))
    return np.stack([top // experts, top % experts], -1)


def explained(table, base):
    return (table - base) / (1 - base) if base < 1 else float("nan")


def fixed_table(model, arrays, rows, clean, train, device, fp16, batch=64):
    """clean: sweep over validation rows with routes; train: sweep over training rows with routes and id_probs
    (and the training rows' tokens and doc under "tokens", "doc")."""
    layers = model.mixture_layers()
    E = len(layers[0].experts)
    tokens, doc = (np.asarray(a[rows]) for a in arrays[:2])
    real = doc != 0
    tab, overall = tables(train["id_probs"], train["id_count"])
    before = losses(clean)

    def run():
        return losses(sweep(model, arrays, rows, batch, device, fp16))

    def with_tables(which, rows_of):
        for l in which:
            model.set_table(l, torch.tensor(rows_of(l), dtype=torch.float32, device=device))
        res = run()
        for l in which:
            model.set_table(l, None)
        return {"loss": res["loss"], "macro": res["macro"], "d_macro": res["macro"] - before["macro"],
                "d_loss": {k: res["loss"][k] - before["loss"][k] for k in res["loss"]}}

    const = lambda l: np.repeat(overall[l][None, :], tab.shape[1], 0)
    out = {"before": before, "train_rows": int(train["rows"]), "ids_seen_in_training": int((train["id_count"] > 0).sum()),
           "layers": []}
    for l in range(len(layers)):
        actual = clean["chosen"][:, :, l]
        t_pair = top_pair(tab[l])[tokens]
        c_pair = np.broadcast_to(top_pair(overall[l]), t_pair.shape)
        b_pair = best_pairs(train["chosen"][:, :, l], train["tokens"], train["doc"], tab.shape[1], E)[tokens]
        agree = {"table": agreement(t_pair, actual, real), "baseline": agreement(c_pair, actual, real),
                 "best_id_table": agreement(b_pair, actual, real)}
        table_loss, base_loss = with_tables([l], lambda i: tab[i]), with_tables([l], const)
        gap = base_loss["macro"] - before["macro"]
        out["layers"].append({
            "layer": l + 1, "routing": agree,
            "share_explained_by_id": {k: explained(agree["table"][k], agree["baseline"][k]) for k in agree["table"]},
            "share_explained_best_id_table": {k: explained(agree["best_id_table"][k], agree["baseline"][k])
                                              for k in agree["table"]},
            "table": table_loss, "baseline": base_loss,
            "loss_recovered_by_id": (base_loss["macro"] - table_loss["macro"]) / gap if gap > 0 else float("nan")})
        print(f"    layer {l + 1}: same pair {agree['table']['same_pair']:.3f} (baseline {agree['baseline']['same_pair']:.3f})"
              f" loss +{table_loss['d_macro']:.4f} (baseline +{base_loss['d_macro']:.4f})", flush=True)
    out["layers_1_to_3"] = with_tables(range(min(3, len(layers))), lambda i: tab[i])
    out["all_layers"] = with_tables(range(len(layers)), lambda i: tab[i])
    out["all_layers_baseline"] = with_tables(range(len(layers)), const)
    return out
