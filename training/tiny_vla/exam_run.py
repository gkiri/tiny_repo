"""exam_run.py - put a trained policy through the exam (SPEC §5), or through the validation layouts (SPEC §9 item 5).

Six checks of 200 layouts each, the same for every policy, run in batches on the bench (bench.BatchBench):
  1 familiar · 2 unseen badge kind as the target · 3 target starts in the held-out corner · 4 held-out sentence
  · 5 swap: two orders that differ in one word, both must succeed · 6 the target jumps while the magnet approaches
  · blank (reported, not gated): no words at all.

The robot loop is the one the course teaches: look, plan 8 commands, carry out the first `execute`, look again.
Every episode's outcome goes to episodes.jsonl (check, index, which order, outcome class, ticks, first badge
picked); summary.json gives each check's success with a 95% Wilson interval, the failure classes, and for checks
2 and 3 how often the policy went for the odd badge when the order (the control order) named another one.

    python -m training.tiny_vla.exam_run --checkpoint runs/s3_flow_seed0/ckpt.pt --head flow --split exam \
        --execute 4 --flow-steps 4 --out results/exam_flow_seed0
    python -m training.tiny_vla.exam_run --checkpoint runs/s2_seed0/ckpt.pt --head tokens --split val --sweep \
        --out results/val_tokens          # commands carried out 1, 2, 4, 8 x every decode (flow: steps 1, 2, 4, 10)
    python -m training.tiny_vla.exam_run --choose results/val_l1 results/val_squared results/val_tokens \
        results/val_flow --out results/choice.json   # each head's setting, then the best simpler head (ruling 5)
    python -m training.tiny_vla.exam_run --exam-opens results/val_flow_seed{0,1,2} --out opening.json
        # ruling 5's condition for opening the exam, from validation summaries of three seeds
    python -m training.tiny_vla.exam_run --time-plans --checkpoint runs/s2_seed0/weights.pt --out plan_times.json
        # the planning time of every head and plan setting, measured the same way for each
    python -m training.tiny_vla.exam_run --gate results/exam_flow_seed{0,1,2}   # SPEC §5's gate over 3 seeds
    python -m training.tiny_vla.exam_run --pointing --checkpoint runs/s1_seed0/weights.pt --out pointing_checks.json
        # early warnings from a trunk alone: pointing on validation episodes of checks 1-5, both sites

What keeps the numbers honest:
  - the exam's layouts come from exam/exam.jsonl, whose hash data.py checks; validation uses data.val_layouts;
  - a sweep runs on validation layouts only (--sweep refuses --split exam), and the settings an exam run used are
    recorded beside its results (with the sha256 of --selection when one is given);
  - a job that must not see the exam sets TINY_VLA_EXAM=closed (job p3 does). Then nothing here reads the exam:
    --split exam, the exam's layouts and the exam's --gate all refuse;
  - the exam runs once per policy: a run refuses if its --out already holds a result (SPEC §9 item 6);
  - toy runs and tests use --split practice, stand-ins for every exam check that never read the exam;
  - the choice of setting follows ruling 5 (SPEC §9): every setting is measured and reported, only 4 or 8 commands
    carried out may be chosen, scores are compared as exact fractions, and ties go to the cheaper setting;
  - stochastic plans (flow, sampled tokens) draw from a generator fixed by (seed, check, order, batch), so a rerun
    gives the same episodes;
  - every policy plays every layout; nothing is dropped, and a run that is still going at tick 80 is a failure.
"""
if __package__ in (None, ""):  # run as a file (python training/tiny_vla/exam_run.py): import as the package
    import sys
    from pathlib import Path
    sys.path[0] = str(Path(__file__).resolve().parents[2])  # the worktree root, in place of this folder
    import training.tiny_vla  # noqa: F401
    __package__ = "training.tiny_vla"

import argparse
from fractions import Fraction
import hashlib
import itertools
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from .bench import MAX_TICKS, OUTCOMES, SUCCESS, BatchBench
from .demonstrator import wilson
from .heads import HEADS, TOKEN_DECODES, Policy, load_trunk_state, make_head, make_trunk, unit_to_commands
from .model import VLAConfig
from .splits import VAL_CHECKS

GATE = {"1": 0.85, "2": 0.70, "3": 0.70, "4": 0.70, "5": 0.70, "6": 0.70}  # SPEC §5, flow's mean over 3 seeds
UNIFORM_GUESS = {"5": 1 / 64}  # a uniform guess of the order (and perfect driving) succeeds 1/8; the swap 1/64
SWEEP_EXECUTE = (1, 2, 4, 8)
SWEEP_FLOW_STEPS = (1, 2, 4, 10)
# Ruling 5: every setting is measured and reported, but only these may be chosen. The arm looks again every
# `execute` ticks at 10 a second, so carrying out 4 or 8 commands leaves 400 ms or more for the next plan.
CHOOSABLE_EXECUTE = (4, 8)
# Ruling 5's condition for opening the exam: the finalist's mean over three seeds on the validation checks.
OPEN_BARS = {c: GATE[c] for c in VAL_CHECKS}  # 85% on check 1, 70% on check 5, 70% on check 6
EXAM_ENV = "TINY_VLA_EXAM"  # a job sets TINY_VLA_EXAM=closed to keep the exam shut (p3 does)


def exam_closed():
    """True when the job running this code keeps the exam closed."""
    return os.environ.get(EXAM_ENV, "") == "closed"


def refuse_if_closed(what):
    if exam_closed():
        raise SystemExit(f"{what}: the exam is closed in this job ({EXAM_ENV}=closed, SPEC 9 ruling 5)")


def load_policy(checkpoint, head_kind, device="cpu"):
    """A Policy from a train.py checkpoint (stage 2: heads.<kind>; stage 3: head), on the averaged weights."""
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    config = VLAConfig.from_run(state["config"])  # the size and stem the checkpoint was trained with
    weights = state["ema"]
    trunk, head = make_trunk(config), make_head(head_kind, config)
    load_trunk_state(trunk, state, str(checkpoint))
    prefix = f"heads.{head_kind}." if any(k.startswith("heads.") for k in weights) else "head."
    if prefix == "head." and state["config"].get("head") not in (None, head_kind):
        raise SystemExit(f"{checkpoint} holds a {state['config']['head']} head, not {head_kind}")
    head.load_state_dict({k[len(prefix):]: v for k, v in weights.items() if k.startswith(prefix)})
    return Policy(trunk, head).to(device).eval()


def generator(seed, check, which, start, device):
    gen = torch.Generator(device=device)
    gen.manual_seed(int(hashlib.sha256(f"{seed}:{check}:{which}:{start}".encode()).hexdigest()[:15], 16))
    return gen


def rollout(policy, episodes, which, execute, plan_kw, device, gen, plan_times=None):
    """Play a batch of episodes to the end: plan 8, carry out `execute`, look again. Returns the BatchBench."""
    bench = BatchBench()
    obs = bench.reset(episodes, which=which)
    if hasattr(policy, "attach"):  # a scripted test policy reads the bench's own states (tests only)
        policy.attach(bench)
    n = len(episodes)
    commands = np.zeros((n, 8, 3), dtype=np.int8)
    for t in range(MAX_TICKS):
        if bench.done.all():
            break
        if t % execute == 0:
            active = np.flatnonzero(~bench.done)
            feed = {k: torch.as_tensor(v[active]).to(device) for k, v in obs.items()}
            start = time.perf_counter()
            unit = policy.plan(feed, gen, **plan_kw)
            if plan_times is not None:
                plan_times.append((time.perf_counter() - start) / len(active))
            commands[active] = unit_to_commands(unit).cpu().numpy()
        obs = bench.step(commands[:, t % execute])
    return bench


def run_check(policy, check, episodes, execute, plan_kw, device, seed, batch, plan_times=None):
    """Every episode of one check, under each order it carries: rows for episodes.jsonl."""
    orders = [0, 1] if check == "5" else [0]
    if check in ("2", "3"):
        orders.append("control")
    rows = []
    for which in orders:
        for start in range(0, len(episodes), batch):
            part = episodes[start:start + batch]
            bench = rollout(policy, part, which, execute, plan_kw, device, generator(seed, check, which, start, device),
                            plan_times)
            for e, order, o, ticks, first in zip(part, bench.orders, bench.outcome, bench.ticks, bench.first_pick):
                rows.append({"check": check, "index": e.index, "which": which, "badge": order.badge,
                             "tray": order.tray, "template": order.template, "outcome": OUTCOMES[int(o)],
                             "success": bool(o == SUCCESS), "ticks": int(ticks), "first_pick": int(first),
                             "odd": e.odd})
    return rows


def rate(k, n):
    low, high = wilson(k, n)
    return {"k": int(k), "n": int(n), "rate": k / n if n else None, "wilson95": [low, high]}


def summarize(check, rows):
    main = [r for r in rows if r["which"] == 0]
    if check == "5":
        second = {r["index"]: r["success"] for r in rows if r["which"] == 1}
        both = [r["success"] and second[r["index"]] for r in main]
        out = rate(sum(both), len(both))
        out["each_order"] = rate(sum(r["success"] for r in rows if r["which"] in (0, 1)), 2 * len(main))
    else:
        out = rate(sum(r["success"] for r in main), len(main))
    out["uniform_guess"] = UNIFORM_GUESS.get(check, 1 / 8)
    out["failures"] = {name: sum(r["outcome"] == name for r in rows if r["which"] in (0, 1))
                       for name in OUTCOMES if name not in ("running", "success")}
    if check in ("2", "3"):
        control = [r for r in rows if r["which"] == "control"]
        went_odd = sum(r["first_pick"] == r["odd"] for r in control)
        out["control_order_success"] = rate(sum(r["success"] for r in control), len(control))
        out["odd_badge_when_another_is_named"] = rate(went_odd, len(control))
    return out


def train_layouts(n):
    """The layouts and orders of the first n training demonstrations, as episodes: the motor pilot's own scenes
    (SPEC §9 item 4: can it complete the jobs it was fitted on?)."""
    from . import data
    from .bench import Episode, Layout, Order
    d = np.load(data.MANIFESTS / "demos.npz")
    return [Episode(Layout(tuple(int(k) for k in d["kinds"][i]), tuple(tuple(int(v) for v in b) for b in d["badges"][i]),
                           tuple(tuple(int(v) for v in t) for t in d["trays"][i]), tuple(int(v) for v in d["magnet"][i])),
                    (Order(*(int(v) for v in d["order"][i])),), check="train", index=i) for i in range(n)]


def practice_layouts(check):
    """Stand-ins for every exam check, for toy runs and tests, so that they never read an exam layout: validation
    layouts for checks 1, 5 and 6; the early-warning layouts for 2, 3 and 4 (the exam's recipe on streams of their
    own, with the odd badge and the control order); and for the blank instruction, check 1's validation layouts with
    the blank sentence. No number measured on these ever chooses anything."""
    from . import data
    from .bench import Episode, Order
    from .words import BLANK
    if check in VAL_CHECKS:
        return data.val_layouts(check)
    if check == "blank":
        return [Episode(e.layout, (Order(e.orders[0].badge, e.orders[0].tray, BLANK),), check="blank", index=e.index)
                for e in data.val_layouts("1")]
    return warning_episodes(check)


def layouts(split, check):
    """Episodes of a check: "exam", "val", "practice" (stand-ins for the exam in toy runs), or "trainN" (the first N
    training demonstrations; check "1" only)."""
    from . import data
    if split.startswith("train"):
        return train_layouts(int(split[5:]))
    if split == "practice":
        return practice_layouts(check)
    if split == "exam":
        refuse_if_closed("the exam's layouts")
        return data.exam_layouts(check)
    return data.val_layouts(check)


def evaluate(policy, split, checks, execute, plan_kw, device, seed, batch, limit=0):
    """{check: (rows, summary)} for one setting."""
    results, plan_times = {}, []
    for check in checks:
        episodes = layouts(split, check)
        if limit:
            episodes = episodes[:limit]
        rows = run_check(policy, check, episodes, execute, plan_kw, device, seed, batch, plan_times)
        results[check] = (rows, summarize(check, rows))
    mean_plan_ms = 1000 * float(np.mean(plan_times)) if plan_times else None
    return results, mean_plan_ms


def settings_grid(head, args):
    """The sweep: commands carried out x (flow steps | token decodes)."""
    if head == "flow":
        return [dict(execute=e, steps=s) for e, s in itertools.product(args.sweep_execute, args.sweep_flow_steps)]
    if head == "tokens":
        return [dict(execute=e, decode=d) for e, d in itertools.product(args.sweep_execute, args.decodes)]
    return [dict(execute=e) for e in args.sweep_execute]


def validation_score(summaries):
    """One number per setting: the mean success over the validation checks (1, 5 as a pair, 6), as an exact
    fraction of successes, so that a tie is decided by ruling 5's tie rule and never by rounding."""
    return sum(Fraction(s["k"], s["n"]) for s in summaries.values()) / len(summaries)


SETTING_RULE = ("ruling 5: every setting is measured; only 4 or 8 commands carried out may be chosen; the highest mean "
                "validation success over checks 1, 5 (both orders) and 6 wins; on a tie the cheaper setting: more "
                "commands carried out, then fewer flow steps; token decodes cost the same, so a tie between them goes "
                "to the decode listed first (likely, expected, sampled)")
HEAD_RULE = ("the best simpler head: the highest score among l1, squared and tokens at their chosen settings; on a tie "
             "the cheaper chosen setting (more commands carried out), then the order l1, squared, tokens")


def setting_rank(row):
    """Ruling 5's order of settings, best last: the score, then more commands carried out, then fewer flow steps,
    then the decode listed first. No two settings of one head share a rank, so the choice never depends on the
    order the settings were measured in."""
    decode = TOKEN_DECODES.index(row["decode"]) if "decode" in row else 0
    return (Fraction(row["score_exact"]), row["execute"], -row.get("steps", 0), -decode)


def choose_setting(table):
    """One head's setting by ruling 5. Settings that carry out 1 or 2 commands are in the table, never chosen."""
    allowed = [row for row in table if row["execute"] in CHOOSABLE_EXECUTE]
    if not allowed:
        raise SystemExit(f"no setting carries out {CHOOSABLE_EXECUTE} commands: ruling 5 allows no choice")
    return max(allowed, key=setting_rank)


def choose_head(per_head):
    """The best simpler head among l1, squared and tokens (flow is a finalist by SPEC §7 and is not compared here)."""
    simpler = [h for h in HEADS if h != "flow"]
    missing = [h for h in simpler if h not in per_head]
    if missing:
        return None, f"not chosen: no sweep for {', '.join(missing)}"
    rank = lambda h: (Fraction(per_head[h]["score_exact"]), per_head[h]["execute"], -simpler.index(h))  # noqa: E731
    return max(simpler, key=rank), "chosen"


def choose(paths, out, checkpoint=None):
    """Ruling 5, once the stage-2 sweeps are done: each head's setting, then the best simpler head. The result is
    written once to `out` and frozen: the finalists use these settings unchanged, on validation and in the exam.
    With `checkpoint`, every sweep must have been measured on that very file (the job's stage-2 weights)."""
    sweeps = {}
    for path in paths:
        sweep = json.loads((Path(path) / "sweep.json").read_text())
        if sweep["split"] != "val" or tuple(sweep.get("checks_swept", ())) != VAL_CHECKS:
            raise SystemExit(f"{path}: a choice uses validation sweeps of checks {VAL_CHECKS} only")
        if sweep["head"] in sweeps:
            raise SystemExit(f"two sweeps for {sweep['head']}")
        sweeps[sweep["head"]] = (path, sweep)
    checkpoints = {s["checkpoint_sha256"] for _, s in sweeps.values()}
    if len(checkpoints) != 1:
        raise SystemExit("the sweeps come from different checkpoints: every head must come from the one stage-2 run")
    if checkpoint and checkpoints != {hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()}:
        raise SystemExit(f"the sweeps were not measured on {checkpoint}")
    per_head = {h: choose_setting(sweeps[h][1]["sweep"]) for h in HEADS if h in sweeps}
    best, status = choose_head(per_head)
    selection = {"per_head": per_head, "best_simpler_head": best, "best_simpler_head_status": status,
                 "finalists": ["flow"] + ([best] if best else []), "stage2_checkpoint_sha256": checkpoints.pop(),
                 "sweeps": {h: {"path": str(p), "sha256": hashlib.sha256((Path(p) / "sweep.json").read_bytes()).hexdigest()}
                            for h, (p, _) in sweeps.items()},
                 "setting_rule": SETTING_RULE, "head_rule": HEAD_RULE}
    Path(out).write_text(json.dumps(selection, indent=1))
    for head, row in per_head.items():
        shown = {k: row[k] for k in ("execute", "steps", "decode") if k in row}
        print(f"[choose] {head}: {shown} score {row['score']:.3f}", flush=True)
    print(f"[choose] best simpler head: {best} ({status})", flush=True)
    return selection


def exam_opens(paths, out=None, seeds=3):
    """Ruling 5's condition for opening the exam: the mean of three seeds' validation summaries at least 85% on
    check 1 and at least 70% on each of checks 5 and 6. A missing seed means the condition is not met."""
    found = [json.loads((Path(p) / "summary.json").read_text()) for p in paths if (Path(p) / "summary.json").exists()]
    for s in found:
        if s["split"] != "val":
            raise SystemExit("the opening condition reads validation summaries only")
    if len({json.dumps(s["setting"], sort_keys=True) for s in found}) > 1:
        raise SystemExit("the seeds were measured at different settings: the setting is frozen after stage 2")
    checks = {}
    for c, bar in OPEN_BARS.items():  # exact fractions, so a mean of exactly 70% is not lost to rounding
        rates = [Fraction(s["checks"][c]["k"], s["checks"][c]["n"]) for s in found]
        mean = sum(rates) / len(rates) if rates else None
        checks[c] = {"rates": [float(r) for r in rates], "mean": None if mean is None else float(mean), "bar": bar,
                     "pass": mean is not None and mean >= Fraction(str(bar))}
    report = {"seeds": [str(p) for p in paths], "seeds_found": len(found), "seeds_needed": seeds,
              "setting": found[0]["setting"] if found else None, "checks": checks,
              "met": len(found) == seeds and all(v["pass"] for v in checks.values()),
              "rule": "SPEC 9 ruling 5: the exam is opened only if the finalist's three seeds average at least 85% on "
                      "validation check 1 and 70% on checks 5 and 6 (each)"}
    if out:
        Path(out).write_text(json.dumps(report, indent=1))
    for c, v in checks.items():
        print(f"[opens] check {c}: mean {v['mean'] if v['mean'] is None else round(v['mean'], 3)} over "
              f"{len(v['rates'])} seeds, bar {v['bar']} -> {'pass' if v['pass'] else 'below'}", flush=True)
    print(f"[opens] the exam may be opened: {'YES' if report['met'] else 'NO'}", flush=True)
    return report


def plan_options(head):
    """The plan settings of a head: flow's steps, the token decodes, or the one plan of l1 and squared."""
    if head == "flow":
        return [{"steps": s} for s in SWEEP_FLOW_STEPS]
    if head == "tokens":
        return [{"decode": d} for d in TOKEN_DECODES]
    return [{}]


@torch.no_grad()
def time_plans(checkpoint, device, batch=200, calls=20, warmup=3):
    """The planning time of every head of a stage-2 checkpoint at every plan setting, measured the same way for each
    head: in one process with nothing else running, on the first frames of validation check 1, for one scene at a
    time and for `batch` scenes at once. The sweep's own times are taken with other sweeps sharing the device, so
    they are kept for the record but not compared."""
    from . import data
    episodes = data.val_layouts("1")[:batch]
    obs = BatchBench().reset(episodes, which=0)
    sync = torch.cuda.synchronize if device.type == "cuda" else (lambda: None)
    report = {}
    for head in HEADS:
        policy = load_policy(checkpoint, head, device)
        rows = []
        for option in plan_options(head):
            row = dict(option)
            for n, key in ((1, "ms_one_scene"), (len(episodes), "ms_per_scene_in_batch")):
                feed = {k: torch.as_tensor(v[:n]).to(device) for k, v in obs.items()}
                gen = generator(0, "timing", n, 0, device)
                for i in range(warmup + calls):
                    if i == warmup:
                        sync()
                        start = time.perf_counter()
                    policy.plan(feed, gen, **option)
                sync()
                row[key] = 1000 * (time.perf_counter() - start) / calls / n
            rows.append(row)
            print(f"[time] {head} {option}: {row['ms_one_scene']:.2f} ms for one scene, "
                  f"{row['ms_per_scene_in_batch']:.3f} ms a scene in a batch of {len(episodes)}", flush=True)
        report[head] = rows
    return report


def gate(paths):
    """SPEC §5's gate over 3 seeds: flow's mean at least 85% on check 1 and 70% on each of checks 2 to 6."""
    summaries = [json.loads((Path(p) / "summary.json").read_text())["checks"] for p in paths]
    means = {c: float(np.mean([s[c]["rate"] for s in summaries])) for c in GATE}
    verdict = {c: {"mean": means[c], "bar": GATE[c], "pass": means[c] >= GATE[c]} for c in GATE}
    report = {"seeds": [str(p) for p in paths], "checks": verdict, "pass": all(v["pass"] for v in verdict.values())}
    print(json.dumps(report, indent=1))
    return report


# Validation episodes for the pointing early warnings. Checks 1 and 5 are data.val_layouts. Checks 2, 3 and 4 have
# no validation episodes in data.py (it gives none, so sweeps can never tune on the held-out kinds, corner or
# sentences), so these are made by the exam's own recipe (splits.make_episode) on streams of their own, registered
# here and used for nothing else: they never train or select anything, and the exam file is never read.
WARNING_STREAMS = {"warn-2": 2002, "warn-3": 2003, "warn-4": 2004}
POINTING_CHECKS = {"1": "familiar", "2": "held-out kind is the target", "3": "target in the held-out region",
                   "4": "held-out sentence", "5": "one-word swap (both orders right)"}


def warning_episodes(check, n=200):
    from . import data, splits
    if check in ("1", "5"):
        return data.val_layouts(check)[:n]
    for name, number in WARNING_STREAMS.items():
        if splits.STREAMS.setdefault(name, number) != number or list(splits.STREAMS.values()).count(number) != 1:
            raise RuntimeError(f"stream {name}/{number} collides with splits.STREAMS")
    return [splits.make_episode(check, i, split="warn") for i in range(n)]


@torch.no_grad()
def pointing_warnings(trunk, device, n=200, batch=200):
    """Within-5 pointing (both axes), badge and tray, at each pointing site, on the first frame of validation
    episodes of checks 1-5. For the swap, an episode counts only if both orders point right."""
    from .pointing import pointing_hits
    report = {}
    for check, label in POINTING_CHECKS.items():
        episodes = warning_episodes(check, n)
        sites = None
        for which in ([0, 1] if check == "5" else [0]):
            got = []
            for start in range(0, len(episodes), batch):
                part = episodes[start:start + batch]
                obs = BatchBench().reset(part, which=which)
                feed = {k: torch.as_tensor(v).to(device) for k, v in obs.items()}
                out = trunk(feed["image"], feed["words"], feed["state"])
                orders = [e.orders[which] for e in part]
                badge = np.array([e.layout.badges[o.badge] for e, o in zip(part, orders)])
                tray = np.array([e.layout.trays[o.tray] for e, o in zip(part, orders)])
                got.append(torch.stack([pointing_hits(*site, badge, tray).cpu() for site in out.points]))
            hits = torch.cat(got, dim=1)          # [sites, episodes, 2]
            sites = hits if sites is None else sites & hits
        report[check] = {"label": label, "n": len(episodes), "sites": {
            name: {"badge": int(sites[i, :, 0].sum()) / len(episodes), "tray": int(sites[i, :, 1].sum()) / len(episodes)}
            for i, name in enumerate(("after_block_3", "after_block_6"))}}
    return report


def load_trunk(checkpoint, device):
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    config = VLAConfig.from_run(state["config"])
    trunk = load_trunk_state(make_trunk(config), state, str(checkpoint))
    return trunk.to(device).eval(), config


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--checkpoint")
    parser.add_argument("--head", choices=HEADS)
    parser.add_argument("--split", default="val", help="val, exam, or trainN (the first N training demonstrations)")
    parser.add_argument("--checks", nargs="+", default=None)
    parser.add_argument("--execute", type=int, default=4)
    parser.add_argument("--flow-steps", type=int, default=4)
    parser.add_argument("--decode", default="likely", choices=TOKEN_DECODES)
    parser.add_argument("--selection", default=None, help="take execute/steps/decode for --head from this file")
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--sweep-execute", type=int, nargs="+", default=list(SWEEP_EXECUTE))
    parser.add_argument("--sweep-flow-steps", type=int, nargs="+", default=list(SWEEP_FLOW_STEPS))
    parser.add_argument("--decodes", nargs="+", default=list(TOKEN_DECODES))
    parser.add_argument("--choose", nargs="+", default=None)
    parser.add_argument("--exam-opens", nargs="+", default=None, help="validation result folders of three seeds")
    parser.add_argument("--time-plans", action="store_true", help="time every head of --checkpoint (stage 2)")
    parser.add_argument("--calls", type=int, default=20, help="timed plans per setting (--time-plans)")
    parser.add_argument("--gate", nargs="+", default=None)
    parser.add_argument("--pointing", action="store_true", help="pointing early warnings for --checkpoint's trunk")
    parser.add_argument("--out", default="results/exam")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch", type=int, default=200)
    parser.add_argument("--limit", type=int, default=0, help="first N layouts per check (toy runs only)")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args(argv)
    if args.choose:
        return choose(args.choose, args.out, args.checkpoint)
    if args.exam_opens:
        return exam_opens(args.exam_opens, args.out)
    if args.gate:
        refuse_if_closed("--gate (the exam's gate)")
        return gate(args.gate)
    if args.split == "exam":
        refuse_if_closed("--split exam")
    torch.set_num_threads(args.threads)
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    if args.pointing:  # validation episodes only; the exam is never read
        from .train import data_fingerprint
        trunk, config = load_trunk(args.checkpoint, device)
        report = {"checkpoint": str(args.checkpoint), "size": config.size, "stem": config.stem, "tolerance": 5,
                  "data": data_fingerprint(False),
                  "checkpoint_sha256": hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest(),
                  "streams_for_checks_2_3_4": WARNING_STREAMS,
                  "checks": pointing_warnings(trunk, device, n=args.limit or 200, batch=args.batch)}
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=1))
        for check, r in report["checks"].items():
            print(f"[pointing] {check} {r['label']}: " + "  ".join(
                f"{site} badge {v['badge']:.3f} tray {v['tray']:.3f}" for site, v in r["sites"].items()), flush=True)
        return report
    if args.time_plans:
        record = {"checkpoint": str(args.checkpoint), "device": str(device), "calls": args.calls,
                  "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                  "checkpoint_sha256": hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest(),
                  "heads": time_plans(args.checkpoint, device, args.batch, args.calls)}
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(record, indent=1))
        return record
    from .splits import EXAM_CHECKS
    trainN = args.split.startswith("train") and args.split[5:].isdigit()
    if args.split not in ("val", "exam", "practice") and not trainN:
        raise SystemExit("--split is val, exam, practice or trainN")
    checks = args.checks or (["1"] if args.split.startswith("train") else
                             list(EXAM_CHECKS if args.split in ("exam", "practice") else VAL_CHECKS))
    if args.sweep and args.split == "exam":
        raise SystemExit("sweeps run on validation layouts only (SPEC §9 item 5)")
    if args.sweep and not set(checks) <= set(VAL_CHECKS):
        raise SystemExit(f"sweeps use validation checks {VAL_CHECKS} only (SPEC §9 ruling 3)")
    out = Path(args.out)
    if args.split in ("exam", "practice") and any((out / name).exists() for name in ("summary.json", "episodes.jsonl")):
        raise SystemExit(f"the exam runs once: {out} already holds a result, so nothing is run again (SPEC 9 item 6)")
    policy = load_policy(args.checkpoint, args.head, device)
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    record = {"checkpoint": str(args.checkpoint), "head": args.head, "split": args.split, "seed": args.seed,
              "limit": args.limit, "batch": args.batch, "device": str(device),  # batch: replays need it
              "checkpoint_sha256": hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest()}
    from .train import data_fingerprint
    record["data"] = data_fingerprint(manifests=args.split.startswith("train"))  # refuses on any but the locked exam

    if args.sweep:
        table = []
        for setting in settings_grid(args.head, args):
            plan_kw = {k: v for k, v in setting.items() if k != "execute"}
            results, plan_ms = evaluate(policy, "val", checks, setting["execute"], plan_kw, device, args.seed,
                                        args.batch, args.limit)
            summaries = {c: s for c, (_, s) in results.items()}  # rate, 95% interval, failure kinds per check
            score = validation_score(summaries)
            table.append({**setting, "score": float(score), "score_exact": f"{score.numerator}/{score.denominator}",
                          "choosable": setting["execute"] in CHOOSABLE_EXECUTE,
                          "plan_ms_per_scene_shared_device": plan_ms, "checks": summaries})
            print(f"[sweep] {args.head} {setting} score {table[-1]['score']:.3f}", flush=True)
        best = choose_setting(table)
        top = max(table, key=setting_rank)  # for the record: the best of all, 1 and 2 commands included
        record.update(checks_swept=list(checks), sweep=table, best=best, best_of_all_settings=top,
                      setting_rule=SETTING_RULE, seconds=round(time.time() - started, 1))
        if device.type == "cuda":
            record["cuda_peak_mb"] = round(torch.cuda.max_memory_allocated(device) / 2 ** 20)
        (out / "sweep.json").write_text(json.dumps(record, indent=1))
        print(f"[sweep] {args.head} chosen: " + json.dumps({k: best[k] for k in best if k != "checks"}), flush=True)
        return record

    setting = {"execute": args.execute, "steps": args.flow_steps, "decode": args.decode}
    if args.selection:
        per_head = json.loads(Path(args.selection).read_text())["per_head"]
        if args.head not in per_head:
            raise SystemExit(f"{args.selection} holds no setting for {args.head}")
        chosen = per_head[args.head]
        setting.update({k: chosen[k] for k in ("execute", "steps", "decode") if k in chosen})
        record["selection_sha256"] = hashlib.sha256(Path(args.selection).read_bytes()).hexdigest()
    plan_kw = {"steps": setting["steps"], "decode": setting["decode"]}
    results, plan_ms = evaluate(policy, args.split, checks, setting["execute"], plan_kw, device, args.seed,
                                args.batch, args.limit)
    with open(out / "episodes.jsonl", "w") as f:
        for rows, _ in results.values():
            for r in rows:
                f.write(json.dumps(r) + "\n")
    record.update(setting=setting, plan_ms_per_scene=plan_ms, seconds=round(time.time() - started, 1),
                  checks={c: s for c, (_, s) in results.items()})
    (out / "summary.json").write_text(json.dumps(record, indent=1))
    for c, s in record["checks"].items():
        print(f"[exam] {args.split} check {c}: {s['k']}/{s['n']} = {s['rate']:.3f}"
              f" (95% {s['wilson95'][0]:.3f}-{s['wilson95'][1]:.3f})", flush=True)
    return record


if __name__ == "__main__":
    main()
