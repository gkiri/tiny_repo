"""who_changed.py - per part, how far its numbers moved between two sets of weights (CAPSTONE-21-DESIGN.md decision 6:
"for every part, its count, whether it was open, and its largest change after the run; a locked part's largest change is
exactly 0").

    TINY_VLA_EXAM=closed python training/tiny_vla/capstone/who_changed.py --after <run>/checkpoints/005000/pretrained_model
        [--before published | <another checkpoint's pretrained_model>]  [--report <area>/reports/load_report.json]

Both files are read tensor by tensor (safetensors) and compared in float32, which holds every bfloat16 and float32 value
exactly, so a change of 0 means the stored numbers are identical. Which parts were open comes from the load report (the
model as the trainer built it); the checkpoint's own config must carry the design's settings (kit.check_config). It
exits 1 if any locked number moved, or if a part that should learn did not move at all.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kit  # noqa: E402


def weights_file(spec):
    if spec == "published":
        return kit.snapshot("policy") / "model.safetensors"
    p = Path(spec)
    return p / "model.safetensors" if p.is_dir() else p


def compare(before, after):
    import torch
    from safetensors import safe_open
    parts = {}
    with safe_open(str(before), framework="pt") as fb, safe_open(str(after), framework="pt") as fa:
        bkeys = set(fb.keys())
        for k in sorted(fa.keys()):
            part = kit.part_of(k)
            p = parts.setdefault(part, {"tensors": 0, "numbers": 0, "largest_change": 0.0, "sum_abs_change": 0.0,
                                        "tensors_changed": 0, "numbers_changed": 0, "dtypes": {}, "not_in_before": []})
            a = fa.get_tensor(k)
            dt = str(a.dtype).replace("torch.", "")
            p["dtypes"][dt] = p["dtypes"].get(dt, 0) + a.numel()
            p["tensors"] += 1
            p["numbers"] += a.numel()
            if k not in bkeys:
                p["not_in_before"].append(k)
                continue
            d = (a.to(torch.float32) - fb.get_tensor(k).to(torch.float32)).abs()
            m = float(d.max()) if d.numel() else 0.0
            p["largest_change"] = max(p["largest_change"], m)
            p["sum_abs_change"] += float(d.sum(dtype=torch.float64))
            p["tensors_changed"] += int(m > 0)
            p["numbers_changed"] += int((d > 0).sum())
            if m > 0:
                ch = p.setdefault("numbers_changed_by_dtype", {})
                ch[dt] = ch.get(dt, 0) + int((d > 0).sum())
        only_before = sorted(bkeys - set(fa.keys()))
    for p in parts.values():
        p["mean_abs_change"] = p.pop("sum_abs_change") / max(1, p["numbers"])
    return parts, only_before


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--after", required=True)
    ap.add_argument("--before", default="published")
    ap.add_argument("--report", type=Path, default=kit.AREA / "reports" / "load_report.json")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    from lerobot.configs.policies import PreTrainedConfig
    import lerobot.policies.smolvla.configuration_smolvla  # noqa: F401
    after_dir = Path(args.after)
    kit.check_config(PreTrainedConfig.from_pretrained(after_dir), str(after_dir))
    report = json.loads(args.report.read_text())
    opened = {part: v["open"] for part, v in report["parts"].items()}
    before, after = weights_file(args.before), weights_file(args.after)
    parts, only_before = compare(before, after)
    for part, p in parts.items():
        p["open"] = opened.get(part, "unknown")
    locked = {k: v for k, v in parts.items() if v["open"] is False}
    open_ = {k: v for k, v in parts.items() if v["open"] is True}
    locked_moved = sorted(k for k, v in locked.items() if v["largest_change"] != 0.0)
    open_still = sorted(k for k, v in open_.items() if v["largest_change"] == 0.0)
    doc = {"before": str(before), "before_sha256": kit.sha256_file(before), "after": str(after),
           "after_sha256": kit.sha256_file(after), "parts": parts, "keys_only_in_before": only_before,
           "locked_parts": sorted(locked), "open_parts": sorted(open_), "locked_parts_moved": locked_moved,
           "open_parts_unmoved": open_still, "rule": "compared in float32; 0 means identical stored numbers"}
    out = args.out or kit.AREA / "results" / "who_changed" / f"{after_dir.parent.name if after_dir.name == 'pretrained_model' else after_dir.name}.json"
    kit.write_json(out, doc)
    for part in sorted(parts, key=lambda q: (parts[q]["open"] is not True, q)):
        p = parts[part]
        print(f"  {part:22s} {p['numbers']:>12,} {'open  ' if p['open'] is True else 'locked'} "
              f"largest change {p['largest_change']:.3g}, numbers changed {p['numbers_changed']:,} "
              f"{p.get('numbers_changed_by_dtype', {})} of {p['dtypes']}", flush=True)
    ok = not locked_moved and not open_still and not only_before and all(not v["not_in_before"] for v in parts.values())
    print(f"who changed {'passed' if ok else 'FAILED'}: {len(locked)} locked parts "
          f"({sum(v['numbers'] for v in locked.values()):,} numbers) moved exactly 0: {not locked_moved}; "
          f"{len(open_)} open parts all moved: {not open_still} ({out})")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
