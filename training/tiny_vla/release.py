"""release.py - the release experiment (SPEC §8): the machine that refuses to let go, as a controlled test.

**A separate diagnostic dataset, never part of bench training.** The magnet holds the named badge, still, exactly
over the named tray. The operator's habit is hold, hold, open, but the three frames are identical, and so is every
other input, so nothing the model sees says which of the three moments it is in. The three label chunks for the
magnet (1 = open) are 00111111, 01111111 and 11111111, equally often, with zero motion and no disturbance.

What each head should learn (written in jobs/release_predictions.json before any training, checked by arithmetic):
the best single answer per slot is L1's median (0, 1, 1) and squared error's mean (1/3, 2/3, 1); the most likely
token is (0, 1, 1); sampled tokens open with 1/3, 2/3, 1 independently (so 101, never demonstrated, appears 1 time in
9); ideal flow samples whole chunks, 001, 011, 111 equally, never 101. Replanning after every command then traps
the one-answer heads for ever (their first command is "hold", and holding recreates the same picture), while
carrying out 2 or more frees them; sampled tokens and flow let go after 3.0 ticks on average.

Two controls: a visible countdown lamp (the frames now differ: 2, 1, 0 pips lit, so every head can know when), and an
operator who opens at once (every label 11111111). If the effect does not appear, the results say so.

    python -m training.tiny_vla.release --out results/release --steps 3000          # train, probe, compare
    python -m training.tiny_vla.release --out results/release --conditions main     # one condition (parallel jobs)
    python -m training.tiny_vla.release --out results/release --compare-only        # merge, judge, RESULTS.json

Each condition trains the four heads with train.py's stage 2 (one frozen trunk pass per batch, identical batches,
identical starting values), then probes them on the bench: 200 fresh holding scenes, the head planning 8 commands,
1, 2, 4 or 8 of them carried out before it looks again, for at most 30 ticks.

Choices the spec left open, made here: the release scenes are familiar layouts and orders from their own streams
(ids 3001-3003, outside data.py's); the frozen trunk is fresh from the seed unless --trunk names one (the frames are
identical, so what the trunk knows cannot decide this experiment); 3,000 steps; the countdown lamp counts down one
pip per tick while the magnet holds; flow is judged at K = 4 steps, and K = 1 and 10 are reported beside it.
"""
if __package__ in (None, ""):  # run as a file (python training/tiny_vla/release.py): import as the package
    import sys
    from pathlib import Path
    sys.path[0] = str(Path(__file__).resolve().parents[2])  # the worktree root, in place of this folder
    import training.tiny_vla  # noqa: F401
    __package__ = "training.tiny_vla"

import argparse
from dataclasses import replace
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import subprocess
import time

import numpy as np
import torch

from .bench import RECORD, SUCCESS, BatchBench, Episode, State, scaled_state, to_record
from .heads import HEADS, Policy, load_trunk_state, make_head, make_trunk, unit_to_commands
from .model import VLAConfig
from .render import render_batch
from .splits import Sfc32, familiar_layout, hash32, train_order
from . import train as T
from . import words

HERE = Path(__file__).resolve().parent
PREDICTIONS = HERE / "jobs" / "release_predictions.json"
STREAM_IDS = {"train": 3001, "val": 3002, "probe": 3003}
CONDITIONS = ("main", "countdown", "immediate")
PATTERNS = {"main": ("00111111", "01111111", "11111111"),
            "countdown": ("00111111", "01111111", "11111111"),
            "immediate": ("11111111",)}
LAMPS = {"main": (-1, -1, -1), "countdown": (2, 1, 0), "immediate": (-1,)}  # the lamp shown with each chunk
EXECUTE = (1, 2, 4, 8)
ROWS = (("l1", {}), ("squared", {}), ("tokens_likely", {"decode": "likely"}),
        ("tokens_expected", {"decode": "expected"}), ("tokens_sampled", {"decode": "sampled"}),
        ("flow", {"steps": 4}), ("flow_k1", {"steps": 1}), ("flow_k10", {"steps": 10}))
DETERMINISTIC = ("l1", "squared", "tokens_likely", "tokens_expected")
STOCHASTIC = ("tokens_sampled", "flow")


def head_of(row):
    return row.split("_")[0] if row.startswith(("tokens", "flow")) else row


# --- the release set ---------------------------------------------------------------------------------------------------

def release_stream(split, index):
    """sfc32 (data.py's generator) on streams of our own, so no release scene repeats a training or exam scene."""
    a = hash32(STREAM_IDS[split] ^ 0xA511E9B3)
    b = hash32(index ^ 0x63D83595)
    return Sfc32(a, b, hash32(a ^ b))


@lru_cache(maxsize=None)
def release_scene(split, index):
    """A familiar layout and one of the 8 orders, in a training template."""
    rng = release_stream(split, index)
    return familiar_layout(rng), train_order(rng)


def holding_state(layout, order, lamp=-1):
    """The magnet exactly over the named tray's centre, on, holding the named badge there."""
    tray = layout.trays[order.tray]
    badges = list(layout.badges)
    badges[order.badge] = tray
    return State(layout.kinds, tuple(badges), layout.trays, tray, on=1, held=order.badge,
                 picked=1 << order.badge, tick=0, lamp=lamp)


def label_chunk(pattern):
    """An open-pattern ("00111111", 1 = open) as data.py's actions: zero motion, magnet column 1 = on."""
    return np.array([[0, 0, 1 - int(c)] for c in pattern], dtype=np.int8)


class ReleaseWorld:
    """data.py's demo_batch interface over the release set, so train.py's stage 2 trains on it unchanged.

    Every batch holds the condition's chunks in equal numbers (as near as n allows), each with its lamp.
    """

    def __init__(self, condition, size=3000):
        self.condition, self.size = condition, size

    def demo_batch(self, rng, n, split="train"):
        patterns, lamps = PATTERNS[self.condition], LAMPS[self.condition]
        idx = rng.integers(0, self.size, n)
        which = rng.permutation(np.arange(n) % len(patterns))
        scenes = [release_scene(split, int(i)) for i in idx]
        states = [holding_state(lay, order, lamps[w]) for (lay, order), w in zip(scenes, which)]
        records = np.array([to_record(s) for s in states], dtype=np.int16).reshape(n, RECORD)
        sentence = lambda lay, o: words.encode(words.sentence(lay.kinds[o.badge], o.tray, o.template))  # noqa: E731
        tray_xy = np.array([lay.trays[o.tray] for lay, o in scenes], dtype=np.int16)
        return dict(image=render_batch(records),
                    words=np.array([sentence(lay, o) for lay, o in scenes], dtype=np.int64),
                    state=np.array([scaled_state(s) for s in states], dtype=np.float32),
                    actions=np.stack([label_chunk(patterns[w]) for w in which]),
                    badge_xy=tray_xy.copy(), tray_xy=tray_xy)

    def pointing_batch(self, rng, n, split="train"):
        raise RuntimeError("the release experiment trains stage 2 only: no pointing scenes")


# --- training ------------------------------------------------------------------------------------------------------------

def train_condition(condition, out, args):
    cfg = T.TrainConfig(stage=2, out=str(out / condition / "train"), seed=args.seed, trunk=args.trunk or "",
                        steps=args.steps, demo_batch=args.batch, workers=args.workers, threads=args.threads,
                        log_every=args.log_every, ckpt_every=max(100, args.steps // 5), val_every=0, val_batches=1,
                        point_eval=0, device=args.device, notes=f"RELEASE EXPERIMENT ({condition}): diagnostic set")
    return T.train(cfg, world=ReleaseWorld(condition, args.scenes))


def load_heads(checkpoint, device):
    """The frozen trunk and the four trained heads (averaged weights) of a release run."""
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    config = VLAConfig.from_run(state["config"])  # the size and stem the run was trained with
    weights = state["ema"]
    trunk = load_trunk_state(make_trunk(config), state, str(checkpoint))
    heads = {}
    for kind in HEADS:
        head = make_head(kind, config)
        prefix = f"heads.{kind}."
        head.load_state_dict({k[len(prefix):]: v for k, v in weights.items() if k.startswith(prefix)})
        heads[kind] = Policy(trunk, head).to(device).eval()
    return heads


# --- the probe -------------------------------------------------------------------------------------------------------------

def probe_generator(seed, *parts, device="cpu"):
    gen = torch.Generator(device=device)
    gen.manual_seed(int(hashlib.sha256(":".join(map(str, (seed,) + parts)).encode()).hexdigest()[:15], 16))
    return gen


def probe_episodes(condition, n):
    """n holding scenes from the probe stream, as bench episodes, and their starting states."""
    scenes = [release_scene("probe", i) for i in range(n)]
    episodes = [Episode(lay, (order,), check=f"release-{condition}", index=i) for i, (lay, order) in enumerate(scenes)]
    states = [holding_state(lay, order, LAMPS[condition][0]) for lay, order in scenes]
    return episodes, states


def first_plans(policy, plan_kw, obs, device, gen, samples):
    """The first plan's three first magnet commands, as open bits, `samples` times per scene: [scenes*samples, 3],
    and the raw magnet values (open fractions) of the first plan for the one-answer heads."""
    feed = {k: torch.as_tensor(v).to(device) for k, v in obs.items()}
    feed = {k: v.repeat_interleave(samples, dim=0) for k, v in feed.items()}
    unit = policy.plan(feed, gen, **plan_kw)
    bits = 1 - unit_to_commands(unit)[:, :3, 2].long()  # magnet off = open = 1
    return bits.cpu().numpy(), ((1 - unit[:, :3, 2].float()) / 2).mean(dim=0).cpu().tolist()


def run_probe(policy, plan_kw, condition, execute, episodes, states, device, gen, horizon):
    """Replan every `execute` commands for at most `horizon` ticks. Returns each probe's release tick (0 = never)
    and whether the badge then lay in the named tray's window."""
    bench = BatchBench()
    bench.reset(episodes)
    bench.states = list(states)
    obs = bench.observe()
    n = len(states)
    released = np.zeros(n, dtype=np.int16)
    commands = np.zeros((n, 8, 3), dtype=np.int8)
    for t in range(horizon):
        active = np.flatnonzero(released == 0)
        if not len(active):
            break
        if t % execute == 0:
            feed = {k: torch.as_tensor(v[active]).to(device) for k, v in obs.items()}
            commands[:] = 0
            commands[active] = unit_to_commands(policy.plan(feed, gen, **plan_kw)).cpu().numpy()
        step = commands[:, t % execute].copy()
        step[released > 0] = (0, 0, 0)
        bench.step(step)
        for i in active:
            s = bench.states[i]
            if s.held < 0:
                released[i] = t + 1
            elif s.lamp > 0:  # the countdown lamp loses one pip per tick while the magnet holds
                bench.states[i] = replace(s, lamp=s.lamp - 1)
        obs = bench.observe()
    in_tray = bench.outcome == SUCCESS
    return released, in_tray


def probe_condition(condition, out, args, device):
    heads = load_heads(out / condition / "train" / "ckpt.pt", device)
    episodes, states = probe_episodes(condition, args.probes)
    bench = BatchBench()
    bench.reset(episodes)
    bench.states = list(states)
    obs0 = bench.observe()
    table = {}
    for row, plan_kw in ROWS:
        policy = heads[head_of(row)]
        samples = args.samples if row in STOCHASTIC or row.startswith("flow") else 1
        bits, values = first_plans(policy, plan_kw, obs0, device, probe_generator(args.seed, condition, row, "first",
                                                                                 device=device), samples)
        patterns = ["".join(map(str, b)) for b in bits.tolist()]
        entry = {"first_three_open_mean": bits.mean(axis=0).tolist(), "first_values_open": values,
                 "patterns": {p: patterns.count(p) / len(patterns) for p in sorted(set(patterns))},
                 "first_plans": len(patterns), "by_execute": {}}
        for execute in EXECUTE:
            ticks, in_tray = run_probe(policy, plan_kw, condition, execute, episodes, states, device,
                                       probe_generator(args.seed, condition, row, execute, device=device), args.horizon)
            hist = {str(k): int((ticks == k).sum()) for k in sorted(set(ticks.tolist()))}
            entry["by_execute"][str(execute)] = {
                "never": float((ticks == 0).mean()), "mean_release_tick": float(ticks[ticks > 0].mean()) if (ticks > 0).any() else None,
                "release_tick_histogram": hist, "dropped_in_tray": float(in_tray.mean())}
        table[row] = entry
        print(f"[release] {condition} {row}: first-three open {np.round(entry['first_three_open_mean'], 3).tolist()} "
              + " ".join(f"E{e}: never {v['never']:.2f} mean {v['mean_release_tick']}" for e, v in entry["by_execute"].items()),
              flush=True)
    result = {"condition": condition, "probes": args.probes, "horizon": args.horizon, "samples": args.samples,
              "rows": table}
    (out / condition / "probe.json").write_text(json.dumps(result, indent=1))
    return result


# --- the comparison with the predictions -------------------------------------------------------------------------------------

def verdicts(results, predictions):
    """Apply the decision rules written before training. Each row: the rule, what was measured, APPEARS or not."""
    out = []

    def judge(name, ok, measured):
        out.append({"rule": name, "measured": measured, "verdict": "APPEARS" if ok else "DOES NOT APPEAR"})

    spec = predictions["spec_predictions"]
    if "main" in results:
        rows = results["main"]["rows"]
        for row in DETERMINISTIC:
            e1, e2 = rows[row]["by_execute"]["1"], rows[row]["by_execute"]["2"]
            judge(f"main · {row}: replanning every command traps it (>= 95% never release)", e1["never"] >= 0.95,
                  e1["never"])
            freed = e2["release_tick_histogram"].get("2", 0) / results["main"]["probes"]
            judge(f"main · {row}: carrying out 2 frees it (>= 95% release at tick 2)", freed >= 0.95, freed)
        for row in STOCHASTIC:
            e1 = rows[row]["by_execute"]["1"]
            mean = e1["mean_release_tick"]
            judge(f"main · {row}: replanning every command, mean release tick in [2.5, 3.5], <= 5% never",
                  mean is not None and 2.5 <= mean <= 3.5 and e1["never"] <= 0.05, {"mean": mean, "never": e1["never"]})
        sq = rows["squared"]["first_values_open"]
        target = spec["first_three_slots_open"]["squared"]
        judge("main · squared: first three outputs within 0.1 of 1/3, 2/3, 1",
              all(abs(a - b) <= 0.1 for a, b in zip(sq, target)), sq)
        p_flow, p_tok = rows["flow"]["patterns"].get("101", 0.0), rows["tokens_sampled"]["patterns"].get("101", 0.0)
        judge("main · flow: 101 in at most 3% of first plans", p_flow <= 0.03, p_flow)
        judge("main · tokens_sampled: 101 in 1/9 +- 0.05 of first plans", abs(p_tok - 1 / 9) <= 0.05, p_tok)
    for condition, tick in (("countdown", "3"), ("immediate", "1")):
        if condition not in results:
            continue
        rows = results[condition]["rows"]
        worst = min(rows[r]["by_execute"][e]["release_tick_histogram"].get(tick, 0) / results[condition]["probes"]
                    for r, _ in ROWS if r in DETERMINISTIC + STOCHASTIC for e in rows[r]["by_execute"])
        judge(f"{condition} · every head, every number carried out: >= 95% release at tick {tick}", worst >= 0.95, worst)
    return out


def predictions_record(path):
    record = {"path": str(path), "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest()}
    try:
        record["committed_in"] = subprocess.run(["git", "log", "--format=%H %cI", "-1", "--", str(path)], cwd=HERE,
                                                capture_output=True, text=True, check=True).stdout.strip()
        record["working_copy_equals_commit"] = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", str(path)],
                                                              cwd=HERE).returncode == 0
    except Exception:  # noqa: BLE001 - a rented job has no .git: the sha256 is the record
        pass
    return record


def compare(out, conditions, predictions_path):
    predictions = json.loads(Path(predictions_path).read_text())
    results = {c: json.loads((out / c / "probe.json").read_text()) for c in conditions if (out / c / "probe.json").exists()}
    report = {"what": "RELEASE EXPERIMENT: a separate diagnostic dataset (SPEC section 8), not bench training",
              "predictions": predictions_record(predictions_path), "git_commit": T.git_commit(),
              "conditions": sorted(results), "verdicts": verdicts(results, predictions),
              "derived_predictions": predictions["derived_predictions"]["release_tick_by_commands_carried_out"],
              "measured": {c: {row: {e: v["mean_release_tick"] if row in STOCHASTIC or row.startswith("flow")
                                     else v["release_tick_histogram"] for e, v in r["by_execute"].items()}
                               for row, r in res["rows"].items()} for c, res in results.items()}}
    (out / "RESULTS.json").write_text(json.dumps(report, indent=1))
    for v in report["verdicts"]:
        print(f"[release] {v['verdict']:>15}  {v['rule']}  (measured {v['measured']})", flush=True)
    missing = [v["rule"] for v in report["verdicts"] if v["verdict"] != "APPEARS"]
    if missing:
        print(f"[release] THE PREDICTED EFFECT DID NOT FULLY APPEAR: {len(missing)} rule(s). Report this.", flush=True)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", default="results/release")
    parser.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=CONDITIONS)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--scenes", type=int, default=3000, help="release scenes in the training set")
    parser.add_argument("--trunk", default="")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--probes", type=int, default=200)
    parser.add_argument("--samples", type=int, default=10, help="first plans per scene for the stochastic rows")
    parser.add_argument("--horizon", type=int, default=30)
    parser.add_argument("--predictions", default=str(PREDICTIONS))
    parser.add_argument("--probe-only", action="store_true")
    parser.add_argument("--compare-only", action="store_true")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)
    torch.set_num_threads(args.threads)
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    args.device = str(device)
    out = Path(args.out)
    if not args.compare_only:
        for condition in args.conditions:
            started = time.time()
            if not args.probe_only:
                train_condition(condition, out, args)
            probe_condition(condition, out, args, device)
            print(f"[release] {condition} done in {time.time() - started:.0f} s", flush=True)
    return compare(out, CONDITIONS, args.predictions)


if __name__ == "__main__":
    main()
