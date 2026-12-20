"""Train a router variant with train.py's own loop: the same recipe, rows, checks and records.

    python3 train_variant.py --model bias --alpha 0 --data DATA --out runs/bias-s1 --seed 1 --steps 11926 --lr ...

Every flag is train.py's (python3 train_variant.py --help lists them); --model also takes the variants in
routers.py (granular, shared, bias, table3). train.py builds a model by name with model.build and speeds it
up with fast.speed_up; here it is handed routers.build_variant and routers.speed_up instead, and nothing
else changes. table3's fixed table is made from the token counts of the training rows before the start.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import fast  # noqa: E402
import routers  # noqa: E402
import train  # noqa: E402


def use_variants(counts=None):
    """Point train.py at the variants. The two names train.py looks up when it builds and speeds up."""
    train.CONFIGS = {**train.CONFIGS, **routers.VARIANTS}          # --model choices
    train.build = lambda name, **kw: routers.build_variant(name, counts=counts, **kw)
    fast.speed_up = routers.speed_up


def main(argv=None):
    use_variants()
    a = train.parse(argv)
    counts = None
    if a.model == "table3":
        if a.data == "synthetic":                                  # train.py writes the rows first: do it here
            a.data = train.make_synthetic(os.path.join(a.out, "synthetic-data"))
        shrink = train.overrides(a.shrink)
        counts = routers.token_counts(a.data, vocab=shrink.get("vocab", 4096))
    use_variants(counts)
    return train.train(a)


if __name__ == "__main__":
    import json
    rec, _, _ = main()
    print(json.dumps({k: rec[k] for k in ("model", "seed", "step", "stopped", "wall_seconds")}))
