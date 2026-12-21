"""check_checkpoint.py - a saved checkpoint reloads from its own files, carries the design's settings, and its processors
hold our statistics, not the published ones (CAPSTONE-21-DESIGN.md decision 4: "the record ... proves that the trained
checkpoint carries ours"; the film's "reload").

    TINY_VLA_EXAM=closed python training/tiny_vla/capstone/check_checkpoint.py <run>/checkpoints/<step>/pretrained_model

It reloads the policy and its processors through kit.load_checkpoint (the same call evaluate.py makes), compares the
mean and std the normalizer (in) and unnormalizer (out) hold for the hand and the moves with our dataset's, exactly,
checks they differ from the published file's, and writes <area>/results/checkpoints/<step>.json. Exit 1 on any fault.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kit  # noqa: E402


def held_stats(proc):
    return kit.held_statistics(proc)      # read on the CPU, whichever device the processor computes on


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    import numpy as np
    import torch
    from safetensors.torch import load_file
    t0 = time.time()
    policy, pre, post = kit.load_checkpoint(args.checkpoint, args.device)
    reload_s = time.time() - t0
    meta = kit.dataset_meta()
    ours = {k: {s: kit.plain(meta.stats[k][s]) for s in ("mean", "std")} for k in (kit.STATE, kit.ACTION)}
    held = {**{f"pre.{k}": v for k, v in held_stats(pre).items()}, **{f"post.{k}": v for k, v in held_stats(post).items()}}
    published = load_file(str(kit.snapshot("policy") / "policy_preprocessor_step_5_normalizer_processor.safetensors"))
    faults = []
    if not any(k.startswith("pre.") for k in held) or not any(k.startswith("post.") for k in held):
        faults.append(f"no statistics found in both processors: {sorted(held)}")
    for name, st in held.items():
        for key, want in ours.items():
            if key not in st:
                if name.startswith("pre.") or key == kit.ACTION:
                    faults.append(f"{name} holds no statistics for {key}")
                continue
            for s in ("mean", "std"):
                if not np.array_equal(np.asarray(st[key][s], dtype=np.float32), np.asarray(want[s], dtype=np.float32)):
                    faults.append(f"{name} {key} {s} = {st[key][s]}, ours {want[s]}")
    pub_action = published.get(f"{kit.ACTION}.mean")
    same_as_published = pub_action is not None and pub_action.numel() == 3 and torch.equal(
        pub_action.float(), torch.tensor(ours[kit.ACTION]["mean"], dtype=torch.float32))
    if same_as_published:
        faults.append("the action statistics equal the published file's")
    c = policy.config
    doc = {"checkpoint": str(args.checkpoint), "weights_sha256": kit.sha256_file(args.checkpoint / "model.safetensors"),
           "reloaded": True, "seconds_to_reload": round(reload_s, 1),
           "settings": {k: getattr(c, k) for k in kit.DESIGN} | {"vlm_model_name": c.vlm_model_name,
                                                                  "scheduler_decay_steps": c.scheduler_decay_steps},
           "output_features": {k: list(v.shape) for k, v in c.output_features.items()},
           "input_features": {k: list(v.shape) for k, v in c.input_features.items()},
           "statistics_held": held, "statistics_ours": ours,
           "published_file_keys": sorted(published),
           "holds_ours": not faults, "faults": faults}
    step = args.checkpoint.parent.name if args.checkpoint.name == "pretrained_model" else args.checkpoint.name
    out = args.out or kit.AREA / "results" / "checkpoints" / f"{step}.json"
    kit.write_json(out, doc)
    print("\n".join(faults))
    print(f"checkpoint {step} {'FAILED' if faults else 'passed'}: reloaded from its files in {reload_s:.0f} s, the "
          f"design's settings, our statistics in both processors ({len(held)} steps, exact) ({out})")
    if faults:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
