"""evaluate.py - the paired measure (CAPSTONE-21-DESIGN.md decision 8): one model on the same held-out practice starts
as every other model, on the batched bench, with fixed seeds.

The starts: the first N validation layouts of check 6 (training/tiny_vla/data.val_layouts("6"), the exam's recipe on the
validation streams; never the exam, whose layouts are never read, and never its held-out templates). Every model plays
every start: plan 8, carry out 4, look again, at most 80 ticks; the bench's own outcome code says how each run ended.
Two ways to play the same starts, both recorded:
  jump on   the batched bench exactly as it plays these episodes (check 6's own event: the named badge jumps once when
            the magnet first comes within 12 of it); the course's own validation measured our model this way
  jump off  the same starts with the event removed: the badges stay where they started, as in every demonstration

    --model published             SmolVLA as published, with our mapping and statistics (the trainer's step 0)
    --model <checkpoint folder>   a fine-tuned checkpoint (…/checkpoints/<step>/pretrained_model), reloaded from its files
    --model ours                  our own 4.9-million flow policy (record.py's final weights; flow steps 10, carry out 4,
                                  the course's chosen setting), played as the course's validation plays it

SmolVLA's noise: a fixed seed per batch of starts and every start planned at every look, so look k of start i draws the
same noise under every SmolVLA model. Moves out: the unscaled 3 numbers x4, rounded half away from zero, clamped to -4..4,
magnet on above 0 (heads.unit_to_commands). Every start's whole track (and every plan) goes to the .npz beside the JSON.

    TINY_VLA_EXAM=closed nice -n 19 python training/tiny_vla/capstone/evaluate.py --model published --n 4 --device cpu
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kit  # noqa: E402

import numpy as np  # noqa: E402

from training.tiny_vla import bench as B  # noqa: E402
from training.tiny_vla import data as D  # noqa: E402
from training.tiny_vla import words as W  # noqa: E402
from training.tiny_vla.demonstrator import wilson  # noqa: E402

CHECK = "6"
EXECUTE = 4
OURS = Path("rented-server-output/stage3/flow_seed0/weights.pt")
OURS_STEPS = 10            # the course's chosen setting for flow (runs/p3/choice.json: carry out 4, flow steps 10)
CHOSEN = (0, 1, 2, 3, 4, 5)  # the 6 starts whose tracks a film draws: the first six, a rule written before any run
LIMITS = ("The same demonstrations taught both: our 6,000 (135,530 frames). Ours also learned from 100,000 pointing "
          "scenes; SmolVLA brings its past (pretraining on other robots, a 450-million-number model). The published "
          "SmolVLA has never seen this bench: it is run with our mapping and our statistics, as fine-tuning starts.")


def starts(n, jump):
    eps = D.val_layouts(CHECK)[:n]
    for e in eps:
        if e.check != CHECK or e.orders[0].template not in W.TRAIN_TEMPLATES:
            raise SystemExit("evaluate: a start that is not a validation layout of check 6")
    return eps if jump else [replace(e, event=None) for e in eps]


def seed_for(seed, jump, start):
    return int(hashlib.sha256(f"{seed}:{CHECK}:{int(jump)}:{start}".encode()).hexdigest()[:15], 16)


def track_row(s):
    return (s.magnet[0], s.magnet[1], s.on, s.held)


def play(plan, episodes, batch, seed, jump, plan_all):
    """Play every start to the end, `batch` starts side by side. plan(obs, sentences, active, ctx) -> unit-scale plans
    [len(active), 8, 3], ctx = (seed, jump, first start of the batch, look). Returns arrays and per-start rows."""
    n = len(episodes)
    tracks = np.full((n, B.MAX_TICKS + 1, 4), -1, dtype=np.int16)
    moves = np.full((n, B.MAX_TICKS, 3), -1, dtype=np.int8)
    plans = np.full((n, B.MAX_TICKS // EXECUTE, 8, 3), np.nan, dtype=np.float32)
    outcome, ticks, first = np.zeros(n, np.int8), np.zeros(n, np.int16), np.full(n, -1, np.int8)
    looks = 0
    for lo in range(0, n, batch):
        part = episodes[lo:lo + batch]
        bench = B.BatchBench()
        obs = bench.reset(part)
        sentences = [W.sentence(e.layout.kinds[o.badge], o.tray, o.template) for e, o in zip(part, bench.orders)]
        for i, s in enumerate(bench.states):
            tracks[lo + i, 0] = track_row(s)
        commands = np.zeros((len(part), 8, 3), dtype=np.int8)
        for t in range(B.MAX_TICKS):
            if bench.done.all():
                break
            if t % EXECUTE == 0:
                active = np.arange(len(part)) if plan_all else np.flatnonzero(~bench.done)
                unit = plan(obs, sentences, active, (seed, jump, lo, t // EXECUTE))
                commands[active] = kit.to_commands(unit).numpy()
                plans[lo + active, t // EXECUTE] = unit.float().numpy()
                looks += 1
            live = np.flatnonzero(~bench.done)
            obs = bench.step(commands[:, t % EXECUTE])
            for i in live:
                moves[lo + i, t] = commands[i, t % EXECUTE]
                tracks[lo + i, t + 1] = track_row(bench.states[i])
        outcome[lo:lo + len(part)] = bench.outcome
        ticks[lo:lo + len(part)] = bench.ticks
        first[lo:lo + len(part)] = bench.first_pick
    rows = []
    for e, o, k, f in zip(episodes, outcome, ticks, first):
        order = e.orders[0]
        rows.append({"index": e.index, "badge": order.badge, "tray": order.tray, "template": order.template,
                     "sentence": W.sentence(e.layout.kinds[order.badge], order.tray, order.template),
                     "outcome": B.OUTCOMES[int(o)], "success": bool(o == B.SUCCESS), "ticks": int(k),
                     "first_pick": int(f)})
    return dict(tracks=tracks, moves=moves, plans=plans, outcome=outcome, ticks=ticks, first_pick=first), rows, looks


def summary(rows):
    k, n = sum(r["success"] for r in rows), len(rows)
    lo, hi = wilson(k, n)
    return {"k": k, "n": n, "rate": k / n if n else None, "wilson95": [lo, hi],
            "failures": {name: sum(r["outcome"] == name for r in rows) for name in B.OUTCOMES
                         if name not in ("running", "success")}}


def smolvla_planner(policy, pre, post, device):
    import torch

    def plan(obs, sentences, active, ctx):
        seed, jump, start, look = ctx
        if look == 0:
            torch.manual_seed(seed_for(seed, jump, start))   # one stream per batch of starts: look k, same noise
            policy.reset()
        batch = kit.model_inputs(obs["image"][active], obs["state"][active], [sentences[i] for i in active])
        with torch.no_grad():
            chunk = policy.predict_action_chunk(pre(batch))
            chunk = post(chunk)
        return chunk.float().cpu()
    return plan


def ours_planner(weights, device):
    import torch
    from training.tiny_vla.exam_run import generator, load_policy
    policy = load_policy(weights, "flow", device)
    state = {}

    def plan(obs, sentences, active, ctx):
        seed, jump, start, look = ctx
        if look == 0:                                        # the course's own validation generator (exam_run)
            state["gen"] = generator(seed, CHECK, 0, start, device)
        feed = {k: torch.as_tensor(v[active]).to(device) for k, v in obs.items()}
        with torch.no_grad():
            return policy.plan(feed, state["gen"], steps=OURS_STEPS).float().cpu()
    return plan


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, help="published | ours | a checkpoint's pretrained_model folder")
    ap.add_argument("--label", default=None, help="the name in the record (default: from --model)")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--jump", choices=("on", "off", "both"), default="both")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=50)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--weights", type=Path, default=OURS, help="for --model ours")
    ap.add_argument("--dtype", choices=("library", "float32"), default="library",
                    help="SmolVLA's number format: the library's (bfloat16 backbone and expert; the rental) or float32 "
                         "(only for a proof on a CPU without bfloat16 arithmetic, where bfloat16 runs ~50x slower)")
    ap.add_argument("--out", type=Path, default=None, help="JSON path (default <area>/results/eval/<label>.json)")
    args = ap.parse_args()
    import torch
    torch.set_num_threads(args.threads)
    t0 = time.time()
    if args.model == "ours":
        label = args.label or "ours"
        plan, plan_all = ours_planner(args.weights, args.device), False
        model = {"label": label, "kind": "ours", "weights": str(args.weights), "weights_sha256": kit.sha256_file(args.weights),
                 "setting": {"execute": EXECUTE, "flow_steps": OURS_STEPS, "plans_active_starts_only": True},
                 "numbers": "about 4.9 million", "noise": "exam_run.generator(0, '6', 0, <batch seed>)"}
    else:
        if args.model == "published":
            label = args.label or "published"
            policy, pre, post, meta = kit.load_published(args.device)
            src = {"repo": kit.PINS["policy"]["repo"], "revision": kit.PINS["policy"]["revision"],
                   "weights_sha256": kit.PINS["policy"]["model_safetensors_sha256"],
                   "statistics": "ours (the dataset's), as the trainer sets them at step 0"}
        else:
            path = Path(args.model)
            label = args.label or (path.parent.name if path.name == "pretrained_model" else path.name)
            policy, pre, post = kit.load_checkpoint(path, args.device)
            src = {"checkpoint": str(path), "weights_sha256": kit.sha256_file(path / "model.safetensors"),
                   "statistics": "the checkpoint's own processors"}
        if args.dtype == "float32":
            policy.to(torch.float32)
        policy.eval()
        c = policy.config
        model = {"label": label, "kind": "smolvla", **src,
                 "dtype": "the library's (bfloat16 backbone and expert, float32 small layers)" if args.dtype == "library"
                          else "float32 (a CPU proof; not the rental's numbers)",
                 "setting": {"chunk_size": c.chunk_size, "n_action_steps": c.n_action_steps, "execute": EXECUTE,
                             "flow_steps": c.num_steps, "empty_cameras": c.empty_cameras,
                             "plans_every_start_every_look": True}}
        plan, plan_all = smolvla_planner(policy, pre, post, args.device), True
    load_s = time.time() - t0
    out = args.out or kit.AREA / "results" / "eval" / f"{label}.json"
    doc = {"about": "Film 21's paired measure (evaluate.py); the record (record_n21.py) reads it.",
           "model": model, "device": args.device,
           "starts": {"source": f'training/tiny_vla/data.val_layouts("{CHECK}")', "n": args.n, "first_index": 0,
                      "exam": "never read (TINY_VLA_EXAM=closed; exam_layouts is never called)"},
           "settings": {"seed": args.seed, "batch": args.batch, "execute": EXECUTE, "max_ticks": B.MAX_TICKS},
           "chosen_tracks": list(CHOSEN[:args.n]), "limits": LIMITS, "runs": {}, "seconds_to_load": round(load_s, 1)}
    arrays = {}
    modes = ("on", "off") if args.jump == "both" else (args.jump,)
    for mode in modes:
        t1 = time.time()
        eps = starts(args.n, mode == "on")
        arr, rows, looks = play(plan, eps, args.batch, args.seed, mode == "on", plan_all)
        secs = time.time() - t1
        s = summary(rows)
        doc["runs"][f"jump_{mode}"] = {"summary": s, "per_start": rows, "looks": looks, "seconds": round(secs, 1),
                                       "seconds_per_look": round(secs / max(1, looks), 3)}
        arrays.update({f"jump_{mode}_{k}": v for k, v in arr.items()})
        print(f"[eval] {label} jump {mode}: {s['k']}/{s['n']} delivered; failures {s['failures']}; {looks} looks, "
              f"{secs:.0f} s", flush=True)
        if args.model == "ours":   # the same starts through the course's own loop (exam_run.rollout): equal outcomes
            from training.tiny_vla.exam_run import generator, load_policy, rollout
            pol = load_policy(args.weights, "flow", args.device)
            same = []
            for lo in range(0, args.n, args.batch):
                b = rollout(pol, eps[lo:lo + args.batch], 0, EXECUTE, {"steps": OURS_STEPS}, args.device,
                            generator(args.seed, CHECK, 0, lo, args.device))
                same += [int(o) for o in b.outcome]
            doc["runs"][f"jump_{mode}"]["course_loop_equal"] = same == [int(o) for o in arr["outcome"]]
            if same != [int(o) for o in arr["outcome"]]:
                raise SystemExit("evaluate: our loop and the course's loop (exam_run.rollout) disagree")
    kit.write_json(out, doc)
    np.savez_compressed(out.with_suffix(".npz"), **arrays)
    line = "; ".join(f"jump {m}: {doc['runs'][f'jump_{m}']['summary']['k']}/{args.n}" for m in modes)
    print(f"evaluated {label} on {args.n} held-out practice starts end to end ({line}) -> {out}")


if __name__ == "__main__":
    main()
