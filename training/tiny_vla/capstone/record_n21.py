"""record_n21.py - everything film 21 shows, in one record: content/courses/tiny-vla/recordings/n21.json + n21.npz
(CAPSTONE-21-DESIGN.md §3 and §5; the card's Record: pinned weights, load report, camera and number mapping, new
scaling statistics, chunk settings, who changed, curves, cost, the reloaded policy, paired runs on held-out practice
benches, never the exam).

It only gathers what the kit's steps wrote into the area, refuses on any inconsistency, and copies nothing by hand:
  reports/pins_check.json, reports/load_report.json, reports/dataset.json        (fetch.py, load_report.py, make_dataset.py)
  runs/probe/probe.json, runs/run/run.json                                       (finetune.sh probe, run)
  results/checkpoints/<step>.json, results/who_changed/<step>.json               (check_checkpoint.py, who_changed.py)
  results/eval/<label>.json + .npz: published, every kept checkpoint, ours       (evaluate.py)

    TINY_VLA_EXAM=closed python training/tiny_vla/capstone/record_n21.py --status final --cost-usd 2.10 --gpu "RTX 4090"
    ... record_n21.py --status proof --out /some/scratch/n21.json     (the kit's local proof; never into content/)

Refusals: evaluations on different starts, seeds or batches; a kept checkpoint without its evaluation, who-changed or
checkpoint check; a locked part that moved; a checkpoint whose processors do not hold our statistics; a "final" record
from a run that is not the rental's (no probe) or written outside content/, or a "proof" record written into content/.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kit  # noqa: E402

import numpy as np  # noqa: E402

CONTENT = kit.ROOT / "content" / "courses" / "tiny-vla" / "recordings" / "n21.json"


def load(path):
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"record: missing {path}")
    return json.loads(path.read_text())


def paired(per_start, a, b):
    """Counts over the same starts: both delivered, only a, only b, neither."""
    both = sum(r[a] == "success" and r[b] == "success" for r in per_start)
    only_a = sum(r[a] == "success" and r[b] != "success" for r in per_start)
    only_b = sum(r[a] != "success" and r[b] == "success" for r in per_start)
    return {"both": both, f"only_{a}": only_a, f"only_{b}": only_b, "neither": len(per_start) - both - only_a - only_b}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--status", choices=("final", "proof"), required=True)
    ap.add_argument("--run", type=Path, default=kit.AREA / "runs" / "run")
    ap.add_argument("--probe", type=Path, default=kit.AREA / "runs" / "probe")
    ap.add_argument("--results", type=Path, default=kit.AREA / "results")
    ap.add_argument("--reports", type=Path, default=kit.AREA / "reports")
    ap.add_argument("--ours", type=Path, default=None, help="our model's evaluation JSON (default results/eval/ours.json)")
    ap.add_argument("--without-ours", action="store_true", help="a proof record without our model (the rehearsal)")
    ap.add_argument("--cost-usd", type=float, default=None)
    ap.add_argument("--gpu", default=None)
    ap.add_argument("--rental", default=None, help="the rental's id, for the cost line")
    ap.add_argument("--out", type=Path, default=CONTENT)
    args = ap.parse_args()
    out = args.out.resolve()
    if args.status == "final" and out != CONTENT.resolve():
        raise SystemExit(f"record: a final record goes to {CONTENT}")
    if args.status == "proof" and out == CONTENT.resolve():
        raise SystemExit("record: a proof record never goes into content/ (the film reads it)")

    pins = load(args.reports / "pins_check.json")
    lr = load(args.reports / "load_report.json")
    dataset = load(args.reports / "dataset.json")
    run = load(args.run / "run.json")
    probe = load(args.probe / "probe.json") if (args.probe / "probe.json").exists() else None
    if args.status == "final" and probe is None:
        raise SystemExit("record: a final record needs the rental's probe (runs/probe/probe.json)")
    if not lr["open_equals_design"]:
        raise SystemExit("record: the load report's open parts are not the design's")

    steps = [c["step"] for c in run["checkpoints"]]
    if args.without_ours and args.status == "final":
        raise SystemExit("record: a final record always measures our model beside the others")
    labels = ["published"] + [f"{s:06d}" for s in steps] + ([] if args.without_ours else ["ours"])
    evals = {}
    for label in labels:
        path = args.ours if (label == "ours" and args.ours) else args.results / "eval" / f"{label}.json"
        evals[label] = load(path)
        evals[label]["_path"] = str(path)
    ref = evals["published"]
    for label, e in evals.items():
        if e["starts"]["source"] != ref["starts"]["source"] or e["starts"]["n"] != ref["starts"]["n"] \
                or e["settings"]["seed"] != ref["settings"]["seed"] or set(e["runs"]) != set(ref["runs"]):
            raise SystemExit(f"record: {label} was measured on other starts or settings than the published model")
        if e["model"]["kind"] == "smolvla" and e["settings"]["batch"] != ref["settings"]["batch"]:
            raise SystemExit(f"record: {label} used another batch (the paired noise needs the same batches)")
        for mode in e["runs"]:
            if [r["index"] for r in e["runs"][mode]["per_start"]] != [r["index"] for r in ref["runs"][mode]["per_start"]]:
                raise SystemExit(f"record: {label} {mode}: other starts")
    checks, who = {}, {}
    for s in steps:
        c = load(args.results / "checkpoints" / f"{s:06d}.json")
        w = load(args.results / "who_changed" / f"{s:06d}.json")
        if not c["holds_ours"]:
            raise SystemExit(f"record: checkpoint {s} does not hold our statistics")
        if w["locked_parts_moved"]:
            raise SystemExit(f"record: checkpoint {s}: locked parts moved: {w['locked_parts_moved']}")
        if evals[f"{s:06d}"]["model"]["weights_sha256"] != c["weights_sha256"]:
            raise SystemExit(f"record: checkpoint {s}: the evaluated weights are not the checked ones")
        checks[s], who[s] = c, w

    modes = sorted(ref["runs"])
    measures = {"starts": ref["starts"], "settings": ref["settings"], "models": labels, "limits": ref["limits"],
                "chosen_tracks": ref["chosen_tracks"]}
    arrays = {}
    for mode in modes:
        per = []
        for i, r0 in enumerate(ref["runs"][mode]["per_start"]):
            row = {k: r0[k] for k in ("index", "badge", "tray", "template", "sentence")}
            row.update({label: evals[label]["runs"][mode]["per_start"][i]["outcome"] for label in labels})
            row["ticks"] = {label: evals[label]["runs"][mode]["per_start"][i]["ticks"] for label in labels}
            per.append(row)
        measures[f"jump_{mode[5:]}"] = {
            "summary": {label: evals[label]["runs"][mode]["summary"] for label in labels},
            "paired_with_published": {label: paired(per, label, "published") for label in labels if label != "published"},
            "per_start": per}
        for label in labels:
            npz = np.load(Path(evals[label]["_path"]).with_suffix(".npz"))
            for k in npz.files:
                if k.startswith(mode):
                    arrays[f"{label}__{k}"] = npz[k]

    curve = []
    lf = run.get("log_freq") or 1
    for i, w in enumerate(run["log_windows"]):
        curve.append({"step": (i + 1) * lf, **{k: w[k] for k in ("loss", "grad_norm", "lr", "update_s")}})
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=kit.ROOT, capture_output=True, text=True).stdout.strip()
    if not commit and (kit.ROOT / "CODE.json").exists():      # the rented machine: the bundle's code, no git
        commit = json.loads((kit.ROOT / "CODE.json").read_text())["commit"]
    doc = {
        "about": "Tiny VLA film 21 (fine-tune a real one): SmolVLA fine-tuned on our demonstrations, measured on held-out "
                 "practice starts beside the published model and our own. Written by training/tiny_vla/capstone/"
                 "record_n21.py from the kit's outputs; never edit by hand.",
        "status": args.status,
        "kit": {"commit": commit, "files": {p.name: kit.sha256_file(p) for p in sorted(kit.HERE.glob("*")) if p.is_file()}},
        "pins": {"lerobot": pins["lerobot"], "hub": {k: {kk: v[kk] for kk in ("repo", "pinned_revision",
                 "model_safetensors_sha256", "model_safetensors_bytes")} for k, v in pins["hub"].items()}},
        "load_report": {k: lr[k] for k in ("loaded", "parts", "numbers_total", "numbers_open", "open_parts",
                                            "open_parts_design", "open_equals_design", "mapping", "library_warnings")},
        "statistics": {"published_file": lr["statistics"]["published_file"], "ours": lr["statistics"]["ours"],
                       "checkpoints_hold_ours": {s: c["holds_ours"] for s, c in checks.items()}},
        "dataset": {k: dataset["check"][k] for k in ("episodes", "frames", "fps", "codebase_version", "features",
                                                      "delta_timestamps", "window_rule", "bytes", "files")},
        "chunk": {k: lr["mapping"][k] for k in ("chunk_size", "n_action_steps", "num_steps")} | {"execute": 4},
        "training": {"probe": probe, "run": {k: run[k] for k in ("steps", "batch", "device", "wall_s", "seconds_per_step")},
                     "curve": curve, "checkpoints": steps},
        "who_changed": {s: {"parts": w["parts"], "locked_parts_moved": w["locked_parts_moved"],
                            "open_parts_unmoved": w["open_parts_unmoved"]} for s, w in who.items()},
        "reloaded": {s: {"weights_sha256": c["weights_sha256"], "seconds_to_reload": c["seconds_to_reload"]}
                     for s, c in checks.items()},
        "measures": measures,
        "cost": {"usd": args.cost_usd, "gpu": args.gpu, "rental": args.rental},
        "inputs": {e["_path"]: kit.sha256_file(e["_path"]) for e in evals.values()},
    }
    kit.write_json(out, doc)
    np.savez_compressed(out.with_suffix(".npz"), **arrays)
    s = measures[f"jump_{modes[0][5:]}"]["summary"]
    print(f"record n21 ({args.status}) -> {out}: " + ", ".join(f"{k} {v['k']}/{v['n']}" for k, v in s.items())
          + f" ({modes[0]})")


if __name__ == "__main__":
    main()
