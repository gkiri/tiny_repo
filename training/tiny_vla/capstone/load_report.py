"""load_report.py - which numbers really loaded, which parts learn, and one training pass at plan 8
(CAPSTONE-21-DESIGN.md decisions 1, 3, 4, 5, 6; the film's "read the load report").

It builds the published SmolVLA exactly as the library's trainer builds it at step 0 (kit.load_published: the pinned
config with the design's settings, make_policy with our dataset's metadata, the published processors with our
statistics) and reports:
  pins        the code, the weights file's revision and sha256, the backbone's
  loaded      every tensor of the model against model.safetensors: loaded and equal, missing (then: equal to the
              backbone's file, or random), unexpected (in the file, not in the model), shape mismatches
  parts       per part: tensors, numbers, dtype, open (learns) or locked, sha256 of its values
  open        the open parts must be exactly the design's (decision 6), else it exits 1
  mapping     camera slots in prepare_images' order (ours in slot 1, slots 2 and 3 masked), the picture size the model
              enlarges to, the hand's and the moves' padding to 32, chunk settings, input and output features
  statistics  the published file's (SO-100 robot) and ours, and which ones the processors now hold
With --fb it then runs one forward and backward pass on 2 of our frames, as the trainer feeds them (the 8-move window
from the library's delta timestamps, the processors, policy.forward): the loss, which parameters got a gradient (only
open ones may), the plan's shape (8 moves of 3 numbers), the seconds it took and the FLOPs it counted.

    TINY_VLA_EXAM=closed nice -n 19 python training/tiny_vla/capstone/load_report.py --fb   -> <area>/reports/load_report.json
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kit  # noqa: E402


class _Catch(logging.Handler):
    def __init__(self):
        super().__init__(logging.WARNING)
        self.lines = []

    def emit(self, record):
        self.lines.append(record.getMessage())


def compare_to_files(policy):
    """Every model tensor against the policy file, and missing ones against the backbone's file."""
    import torch
    from safetensors import safe_open
    state = policy.state_dict()
    pfile = kit.snapshot("policy") / "model.safetensors"
    vfile = kit.snapshot("vlm") / "model.safetensors"
    rows, unexpected, mismatched = {}, [], []
    with safe_open(str(pfile), framework="pt") as f:
        keys = set(f.keys())
        file_dtypes = {}
        for k in sorted(keys):
            if k not in state:
                unexpected.append(k)
                continue
            t = f.get_tensor(k)
            file_dtypes[str(t.dtype)] = file_dtypes.get(str(t.dtype), 0) + 1
            m = state[k]
            if tuple(t.shape) != tuple(m.shape):
                mismatched.append({"key": k, "file": list(t.shape), "model": list(m.shape)})
                rows[k] = "shape mismatch"
                continue
            m = m.detach().cpu()                       # the file is read on the CPU; the model may be on the card
            rows[k] = "loaded, equal" if torch.equal(t.to(m.dtype), m) else "loaded, NOT equal"
    missing = [k for k in state if k not in keys]
    if missing:
        prefix = "model.vlm_with_expert.vlm."
        with safe_open(str(vfile), framework="pt") as f:
            vkeys = set(f.keys())
            for k in missing:
                vk = k[len(prefix):] if k.startswith(prefix) else None
                m = state[k].detach().cpu()
                if vk in vkeys and torch.equal(f.get_tensor(vk).to(m.dtype), m):
                    rows[k] = "missing; equal to the backbone's file"
                else:
                    rows[k] = "missing; random (not in either file)"
    return rows, sorted(missing), unexpected, mismatched, file_dtypes


def parts_table(policy, rows):
    import torch
    params = dict(policy.named_parameters())
    state = policy.state_dict()
    table = {}
    for name, t in state.items():
        part = kit.part_of(name)
        p = table.setdefault(part, {"tensors": 0, "numbers": 0, "dtypes": set(), "open": set(), "how": {}, "_t": {}})
        p["tensors"] += 1
        p["numbers"] += t.numel()
        p["dtypes"].add(str(t.dtype).replace("torch.", ""))
        p["open"].add(bool(params[name].requires_grad) if name in params else False)
        p["how"][rows.get(name, "?")] = p["how"].get(rows.get(name, "?"), 0) + 1
        p["_t"][name] = t
    out = {}
    for part, p in table.items():
        out[part] = {"tensors": p["tensors"], "numbers": p["numbers"], "dtypes": sorted(p["dtypes"]),
                     "open": (True if p["open"] == {True} else False if p["open"] == {False} else "mixed"),
                     "how_loaded": p["how"], "sha256": kit.tensor_digest(p["_t"])}
    total = sum(v["numbers"] for v in out.values())
    open_n = sum(v["numbers"] for v in out.values() if v["open"] is True)
    return out, total, open_n


def mapping(policy, pre):
    cfg = policy.config
    return {
        "image_features_in_order": list(cfg.image_features),
        "empty_cameras": cfg.empty_cameras,
        "resize_imgs_with_padding": list(cfg.resize_imgs_with_padding),
        "chunk_size": cfg.chunk_size, "n_action_steps": cfg.n_action_steps, "num_steps": cfg.num_steps,
        "max_state_dim": cfg.max_state_dim, "max_action_dim": cfg.max_action_dim,
        "input_features": {k: {"type": v.type.value, "shape": list(v.shape)} for k, v in cfg.input_features.items()},
        "output_features": {k: {"type": v.type.value, "shape": list(v.shape)} for k, v in cfg.output_features.items()},
        "normalization_mapping": {k: v.value for k, v in cfg.normalization_mapping.items()},
        "vlm_model_name": cfg.vlm_model_name, "load_vlm_weights": cfg.load_vlm_weights,
        "train_expert_only": cfg.train_expert_only, "freeze_vision_encoder": cfg.freeze_vision_encoder,
        "train_state_proj": cfg.train_state_proj, "dtype_setting": getattr(cfg, "dtype", None),
        "preprocessor_steps": [type(s).__name__ for s in pre.steps],
    }


def statistics(pre, post, meta):
    """The published file's statistics, ours, and the ones the processors hold now."""
    import numpy as np
    from safetensors.torch import load_file
    folder = kit.snapshot("policy")
    published = {k: kit.plain(v) for k, v in load_file(str(folder / "policy_preprocessor_step_5_normalizer_processor.safetensors")).items()}
    ours = {k: {s: kit.plain(v) for s, v in meta.stats[k].items() if s in ("mean", "std", "min", "max")}
            for k in (kit.STATE, kit.ACTION)}
    held = {f"{name}.{step}": v for name, proc in (("preprocessor", pre), ("postprocessor", post))
            for step, v in kit.held_statistics(proc).items()}
    ok = all(np.allclose(np.asarray(h[k][s]), np.asarray(ours[k][s]), rtol=0, atol=0)
             for h in held.values() for k in h for s in h[k])
    return {"published_file": published, "ours": ours, "held_by_processors": held, "processors_hold_ours": bool(ok)}


def forward_backward(policy, pre, meta, seed=0):
    import torch
    from torch.utils.data import default_collate
    from torch.utils.flop_counter import FlopCounterMode
    from lerobot.datasets import LeRobotDataset
    from lerobot.datasets.factory import resolve_delta_timestamps
    torch.manual_seed(seed)

    def sync():                               # the card runs ahead of Python: time its work once it has finished
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    delta = resolve_delta_timestamps(policy.config, meta)
    ds = LeRobotDataset(kit.DATASET_REPO, root=kit.DATASET, delta_timestamps=delta)
    raw = default_collate(ds.__getitems__([5, len(ds) - 2]))     # a mid-run frame and one whose window passes the end
    batch = pre(dict(raw))
    images, masks = policy.prepare_images(batch)
    seen = {}

    def note(key, shape):                     # a forward hook must return None, or it replaces the module's output
        seen.setdefault(key, list(shape))

    vlm = policy.model.vlm_with_expert.get_vlm_model()
    hooks = [vlm.connector.register_forward_hook(lambda m, i, o: note("connector_out", o.shape)),
             vlm.vision_model.register_forward_pre_hook(
                 lambda m, args, kwargs: note("vision_in", (args[0] if args else kwargs["pixel_values"]).shape),
                 with_kwargs=True)]
    policy.train()
    for p in policy.parameters():
        p.grad = None
    t0 = time.time()
    flops = FlopCounterMode(display=False)
    with flops:
        loss, info = policy.forward(batch)
        loss.backward()
    sync()
    fb_s = time.time() - t0
    for h in hooks:
        h.remove()
    params = dict(policy.named_parameters())
    got = {n for n, p in params.items() if p.grad is not None}
    opened = {n for n, p in params.items() if p.requires_grad}
    nonzero_open_parts = sorted({kit.part_of(n) for n in got if bool(params[n].grad.abs().sum().cpu() > 0)})
    policy.eval()
    t0 = time.time()
    with torch.no_grad():
        plan = policy.predict_action_chunk(dict(batch))
    sync()
    plan_s = time.time() - t0
    return {
        "batch": 2, "frames": [5, len(ds) - 2],
        "batch_shapes": {k: list(v.shape) for k, v in raw.items() if hasattr(v, "shape")},
        "action_is_pad": raw["action_is_pad"].cpu().tolist(),
        "images_into_model": [list(i.shape) for i in images], "image_masks": [m.cpu().tolist() for m in masks],
        "vision_encoder_input": seen.get("vision_in"), "tokens_per_image": (seen.get("connector_out") or [None, None])[1],
        "loss": float(loss.item()), "loss_finite": bool(torch.isfinite(loss).item()),
        "loss_info": {k: float(v.detach().cpu()) if hasattr(v, "detach") else float(v) for k, v in info.items()},
        "grads": {"params_with_grad": len(got), "open_params": len(opened), "grad_only_on_open": got <= opened,
                  "every_open_param_has_grad": opened <= got, "parts_with_nonzero_grad": nonzero_open_parts},
        "plan_shape": list(plan.shape), "plan_finite": bool(torch.isfinite(plan).all().item()),
        "seconds_forward_backward": round(fb_s, 2), "seconds_plan_10_flow_steps": round(plan_s, 2),
        "flops_forward_backward": int(flops.get_total_flops()),
        "threads": torch.get_num_threads(),
        "cuda_peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else None,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fb", action="store_true", help="also one forward and backward pass at batch 2 with plan 8")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", type=Path, default=kit.AREA / "reports" / "load_report.json")
    args = ap.parse_args()
    import torch
    torch.set_num_threads(args.threads)
    catch = _Catch()
    logging.getLogger().addHandler(catch)
    t0 = time.time()
    policy, pre, post, meta = kit.load_published(args.device)
    load_s = time.time() - t0
    rows, missing, unexpected, mismatched, file_dtypes = compare_to_files(policy)
    parts, total, open_n = parts_table(policy, rows)
    open_parts = sorted(p for p, v in parts.items() if v["open"] is True)
    mixed = sorted(p for p, v in parts.items() if v["open"] == "mixed")
    report = {
        "pins": {**kit.PINS, "weights_file": str(kit.snapshot("policy") / "model.safetensors"),
                 "weights_file_sha256": kit.sha256_file(kit.snapshot("policy") / "model.safetensors")},
        "seconds_to_load": round(load_s, 1),
        "library_warnings": [w[:400] for w in catch.lines],
        "loaded": {"model_tensors": len(rows), "file_dtypes": file_dtypes,
                   "counts": {h: sum(1 for v in rows.values() if v == h) for h in sorted(set(rows.values()))},
                   "missing": missing, "unexpected": unexpected, "shape_mismatches": mismatched,
                   "not_equal": sorted(k for k, v in rows.items() if "NOT" in v),
                   "random": sorted(k for k, v in rows.items() if "random" in v)},
        "parts": parts, "numbers_total": total, "numbers_open": open_n,
        "open_parts": open_parts, "open_parts_design": sorted(kit.OPEN_PARTS), "mixed_parts": mixed,
        "open_equals_design": open_parts == sorted(kit.OPEN_PARTS) and not mixed,
        "mapping": mapping(policy, pre),
        "statistics": statistics(pre, post, meta),
    }
    if args.fb:
        report["forward_backward"] = forward_backward(policy, pre, meta)
    kit.write_json(args.out, report)
    lo = report["loaded"]["counts"]
    print(f"[load] {total:,} numbers, {open_n:,} open ({100 * open_n / total:.1f}%); tensors: {lo}; "
          f"unexpected {len(unexpected)}, shape mismatches {len(mismatched)}, random {len(report['loaded']['random'])}",
          flush=True)
    print(f"[load] open parts {open_parts} == design: {report['open_equals_design']}", flush=True)
    if args.fb:
        fb = report["forward_backward"]
        print(f"[fb] loss {fb['loss']:.4f}, grads only on open parts: {fb['grads']['grad_only_on_open']}, every open "
              f"part got one: {fb['grads']['every_open_param_has_grad']}, plan {fb['plan_shape']}, "
              f"{fb['seconds_forward_backward']} s, {fb['flops_forward_backward'] / 1e12:.2f} TFLOP", flush=True)
    bad = not report["open_equals_design"] or report["loaded"]["not_equal"] or mismatched or not report["statistics"]["processors_hold_ours"]
    if args.fb:
        g = report["forward_backward"]
        bad = bad or not (g["loss_finite"] and g["grads"]["grad_only_on_open"] and g["grads"]["every_open_param_has_grad"]
                          and g["plan_shape"][1:] == [8, 3] and g["plan_finite"])
    print(f"load report {'FAILED' if bad else 'passed'}: weights {kit.PINS['policy']['revision'][:8]} loaded "
          f"({lo.get('loaded, equal', 0)} tensors equal to the file), open parts as designed, our statistics in the "
          f"processors{', one forward and backward at batch 2 with plan 8' if args.fb else ''} ({args.out})")
    if bad:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
