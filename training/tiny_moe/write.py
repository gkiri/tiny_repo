"""Let Troupe write: one token at a time, with a key-value cache.

    python3 write.py --ckpt runs/troupe-s1/final.pt --prompt 1 --temperature 0.8 --top-p 0.95 --seed 3

Each new token runs through the model once; the keys and values of everything before it are kept
in the cache, so nothing is recomputed (test_model.py checks the cache gives the same logits as
running the whole text again). Writing stops at <end> or at the 512-token window. A show is one
scene document, then one tune document in a fresh context (an empty cache).
"""
import argparse, json, os, sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import DRAW, END, SCENE, TUNE, from_checkpoint  # noqa: E402


def pick(logits, temperature=1.0, top_p=1.0, generator=None):
    """The next id. temperature 0 takes the likeliest; top_p keeps the smallest set of likeliest ids
    whose probabilities reach top_p, and draws from those."""
    if temperature == 0:
        return int(logits.argmax())
    probs = torch.softmax(logits.double().cpu() / temperature, dim=-1)
    if top_p < 1.0:
        p, order = probs.sort(descending=True)
        keep = (p.cumsum(0) - p) < top_p          # an id stays if the ones before it fall short of top_p
        probs = torch.zeros_like(probs).scatter_(0, order[keep], p[keep])
    return int(torch.multinomial(probs / probs.sum(), 1, generator=generator))


@torch.no_grad()
def write(model, prompt, max_new=511, temperature=1.0, top_p=1.0, seed=0, stop=END, routing=False):
    """Continue `prompt` (a list of ids). Returns {"ids": new ids, "routing": per token, per layer}.

    routing[t][layer] = [[expert, expert], [weight, weight]] for every token the model processed
    (the prompt, then each new token as it is fed back). It describes how token t was handled,
    which helps predict token t + 1.
    """
    device = next(model.parameters()).device
    model.eval()
    generator = torch.Generator().manual_seed(seed)
    cache = model.new_cache()
    room = model.cfg.window - len(prompt)
    new, routes = [], []

    def run(ids):
        logits, _, r = model(torch.tensor([ids], device=device), routing=routing, cache=cache)
        if routing and r[0] is not None:
            for t in range(len(ids)):
                routes.append([[r_l["chosen"][0, t].tolist(), [round(w, 4) for w in r_l["weights"][0, t].tolist()]]
                               for r_l in r])
        return logits[0, -1]

    logits = run(list(prompt))
    while len(new) < min(max_new, room):
        nxt = pick(logits, temperature, top_p, generator)
        new.append(nxt)
        if nxt == stop or len(new) == min(max_new, room):
            break
        logits = run([nxt])
    return {"ids": new, "routing": routes if routing else None}


def show(model, scene_prompt=(SCENE,), tune_prompt=(TUNE,), seed=0, **kw):
    """A whole show: the scene and its drawing, then a tune in a fresh context."""
    scene = write(model, list(scene_prompt), seed=seed, **kw)
    tune = write(model, list(tune_prompt), seed=seed + 1, **kw)
    return {"scene_prompt": list(scene_prompt), "scene": scene["ids"], "tune_prompt": list(tune_prompt),
            "tune": tune["ids"], "drew": DRAW in list(scene_prompt) + scene["ids"]}


def load_vocab(path):
    """id -> text, from vocab.json in any plain layout: a list, {"tokens": [...]}, {text: id} or {id: text}."""
    with open(path) as f:
        v = json.load(f)
    if isinstance(v, dict) and isinstance(v.get("tokens"), list):
        v = v["tokens"]
    if isinstance(v, list):
        out = {i: (t if isinstance(t, str) else str(t)) for i, t in enumerate(v)}
    elif all(isinstance(x, int) for x in v.values()):
        out = {i: t for t, i in v.items()}
    else:
        out = {int(i): t for i, t in v.items()}
    return {i: t.replace("\u0120", " ").replace("\u010a", "\n") for i, t in out.items()}  # GPT-2's marks for space, newline


def decode(ids, vocab):
    names = {0: "<pad>", 1: "<scene>", 2: "<draw>", 3: "<tune>", 4: "<end>"}
    return "".join(vocab.get(i, names.get(i, f"<{i}>")) for i in ids)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--prompt", default=str(SCENE), help="comma-separated ids to start from")
    ap.add_argument("--max-new", type=int, default=511)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--routing", action="store_true")
    ap.add_argument("--vocab", default=None, help="vocab.json, to print text as well as ids")
    a = ap.parse_args()
    model = from_checkpoint(a.ckpt, "cuda" if torch.cuda.is_available() else "cpu")
    prompt = [int(x) for x in a.prompt.split(",") if x.strip()]
    out = write(model, prompt, a.max_new, a.temperature, a.top_p, a.seed, routing=a.routing)
    if a.vocab:
        out["text"] = decode(prompt + out["ids"], load_vocab(a.vocab))
    print(json.dumps(out))


if __name__ == "__main__":
    main()
