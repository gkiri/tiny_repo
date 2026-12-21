"""train.py - the three training stages of SPEC §7. Every run is resumable and writes RUN.json.

  stage 1  pointing     the trunk alone, on demonstration frames and pointing scenes, with the pointing loss.
  stage 2  comparison   the trunk frozen (from stage 1); the four heads on identical batches, steps, learning rate
                        and weight averaging. The trunk runs once per batch and all four heads read its cache.
  stage 3  finalist     one head and the trunk end to end, pointing loss kept. Three seeds per finalist.
           --demos 128  stage 3 on the first 128 demonstrations only: the motor pilot (SPEC §9 item 4).

    python -m training.tiny_vla.train --stage 1 --out runs/s1_seed0 --seed 0
    python -m training.tiny_vla.train --stage 2 --out runs/s2_seed0 --trunk runs/s1_seed0/ckpt.pt
    python -m training.tiny_vla.train --stage 3 --head flow --out runs/s3_flow_seed0 --trunk runs/s1_seed0/ckpt.pt
    (the same works as python training/tiny_vla/train.py ...)

Run it again with the same --out and it resumes from the last checkpoint.

The recipe (SPEC §7, "start from"): AdamW at 3e-4 with a warm-up and a cosine decay, weight decay 0.05, 128
demonstration frames and 32 pointing scenes a batch, 20,000 steps, bfloat16 (on a GPU), and an exponential average
of the weights (0.999) that every evaluation uses. No image shifts, so no label ever has to move with one.

What makes the head comparison fair, and where it is enforced:
  - the same starting values: heads.make_heads builds every expert from one seed;
  - the same batches: one batch per step, one trunk pass, every head reads the same cache (stage2_losses);
  - the same steps, learning-rate curve, clipping and averaging: one loop, one schedule, applied to each head alike;
  - batch i is drawn by a generator seeded with (seed, stream, i), so a stage 3 run of another head with the same
    seed sees the very same batches, and a resumed run sees what it would have seen.

Choices the spec left open, made here:
  - warm-up over the first 5% of the steps (1,000 of 20,000), then cosine decay to 0;
  - weight decay on matrices and embeddings (every parameter with 2 or more dimensions), not on norms or biases;
  - gradients clipped to norm 1.0 per model; in stage 2 per head, so one head's gradient never limits another's;
  - the average starts as the weights and uses decay min(0.999, (1 + step) / (10 + step)), so a short run's
    average is not stuck at the starting values;
  - the pointing loss is the mean over its two sites (after blocks 3 and 6); stage 3's loss is action + pointing;
  - stage 2 draws demonstration frames only (a frozen trunk has nothing to learn from pointing scenes);
  - stage 3's trunk starts from a stage 1 checkpoint (--trunk) and its expert from the seed;
  - validation uses fixed frames of data.py's "val" split (fresh familiar scenes), the same for every run.
"""
if __package__ in (None, ""):  # run as a file (python training/tiny_vla/train.py): import as the package
    import sys
    from pathlib import Path
    sys.path[0] = str(Path(__file__).resolve().parents[2])  # the worktree root, in place of this folder
    import training.tiny_vla  # noqa: F401
    __package__ = "training.tiny_vla"

import argparse
import copy
import dataclasses
from dataclasses import MISSING, asdict, dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np
import torch
from torch import nn

from .expert import Cache
from .heads import HEADS, actions_to_unit, load_trunk_state, make_head, make_heads, make_trunk, unit_to_commands
from .model import VLAConfig, parameter_count
from .pointing import pointing_hits, pointing_loss

HERE = Path(__file__).resolve().parent
STREAMS = {"demo": 1, "point": 2, "val_demo": 3, "val_point": 4}
VAL_SEED = 0  # validation frames do not depend on the run's seed: every run is judged on the same frames


@dataclass
class TrainConfig:
    stage: int = 1
    out: str = "runs/tiny_vla"
    seed: int = 0
    head: str = "flow"  # stage 3 only
    heads: tuple = HEADS  # stage 2 only
    trunk: str = ""  # a checkpoint to take the trunk from (stages 2 and 3)
    demos: int = 0  # 0 = every demonstration; 128 = the motor pilot
    steps: int = 20000
    schedule_steps: int = 0  # 0 = steps; a timing run sets 20000 to keep the full run's curve
    demo_batch: int = 128
    point_batch: int = 32
    lr: float = 3e-4
    warmup_frac: float = 0.05
    weight_decay: float = 0.05
    clip: float = 1.0
    ema: float = 0.999
    point_weight: float = 1.0
    precision: str = "auto"  # auto = bf16 on a GPU, fp32 on a CPU
    device: str = "auto"
    workers: int = 2
    threads: int = 4
    log_every: int = 50
    ckpt_every: int = 1000
    val_every: int = 2000
    val_batches: int = 2
    point_eval: int = 2000  # val pointing scenes and val demonstration frames scored at the end (stages 1, 3)
    timing_skip: int = 20  # steps left out of seconds_per_step (warm-up, allocator, first batches)
    time_limit: float = 0.0  # seconds; 0 = none. On reaching it: checkpoint, RUN.json, exit code 75
    stem: str = "auto"  # "patch" or "conv"; auto: --trunk's stem, else patch
    size: str = "auto"  # "small" or "base" (SPEC §9 rulings 2 and 4); auto: --trunk's size, else small
    flow_steps: int = 4
    notes: str = ""
    extra: dict = field(default_factory=dict)


# --- where the batches come from ---------------------------------------------------------------------------------------

def default_world():
    """Lane A's data.py: demo_batch(rng, n, split) and pointing_batch(rng, n, split), pictures drawn on demand."""
    from . import data
    return data


def batch_rng(seed, stream, index):
    """The generator for batch `index` of a stream: the same numbers every time, on any machine."""
    return np.random.default_rng([seed, STREAMS[stream], index])


def demo_subset_batch(world, rng, n, demos):
    """n frames drawn uniformly from the frames of the first `demos` demonstrations (the motor pilot).

    data.py draws from all demonstrations; for a subset we use its frame table and its own batch maker, so the
    pictures, words and labels are made exactly as demo_batch makes them.
    """
    src = world.demo_frames("train")
    pool = np.flatnonzero(src["demo"] < demos)
    idx = rng.choice(pool, n)
    out = world._batch(src, idx)
    out["actions"] = src["actions"][idx]
    return out


class Batches(torch.utils.data.Dataset):
    """Batch number i of a run, the same every time it is asked for. A DataLoader's workers draw them ahead."""

    def __init__(self, world, cfg):
        self.world, self.cfg = world, cfg

    def __len__(self):
        return self.cfg.steps

    def __getitem__(self, i):
        cfg = self.cfg
        rng = batch_rng(cfg.seed, "demo", i)
        if cfg.demos:
            demo = demo_subset_batch(self.world, rng, cfg.demo_batch, cfg.demos)
        else:
            demo = self.world.demo_batch(rng, cfg.demo_batch)
        point = None
        if cfg.stage != 2 and cfg.point_batch:
            point = self.world.pointing_batch(batch_rng(cfg.seed, "point", i), cfg.point_batch)
        return {"step": i, "demo": demo, "point": point}


def to_device(part, device):
    """numpy (or tensor) arrays -> tensors on the device; actions to the model's [-1, 1] scale."""
    if part is None:
        return None
    out = {k: torch.as_tensor(np.asarray(v)) for k, v in part.items()}
    out = {k: v.to(device, non_blocking=True) for k, v in out.items()}
    out["words"], out["state"] = out["words"].long(), out["state"].float()
    out["badge_xy"], out["tray_xy"] = out["badge_xy"].long(), out["tray_xy"].long()
    if "actions" in out:
        out["actions"] = actions_to_unit(out["actions"])
    return out


def joined(demo, point):
    """Demonstration frames, then pointing scenes, as one batch for the trunk."""
    if point is None:
        return demo
    return {k: torch.cat([demo[k], point[k]]) for k in ("image", "words", "state", "badge_xy", "tray_xy")}


# --- the losses of each stage --------------------------------------------------------------------------------------------

def trunk_pointing_loss(out, batch):
    """The pointing loss, averaged over its two sites (after blocks 3 and 6)."""
    terms = [pointing_loss(logits, offsets, batch["badge_xy"], batch["tray_xy"]) for logits, offsets in out.points]
    loss = sum(t[0] for t in terms) / len(terms)
    parts = {f"{k}_site{i + 1}": v for i, (_, p) in enumerate(terms) for k, v in p.items()}
    return loss, parts


def step_generator(seed, step, device, salt=0):
    """The random stream of one training step (flow's times and noise): fixed by the seed and the step."""
    gen = torch.Generator(device=device)
    gen.manual_seed(int(hashlib.sha256(f"{seed}:{step}:{salt}".encode()).hexdigest()[:15], 16))
    return gen


def stage2_losses(trunk, heads, demo, seed, step):
    """Stage 2: one frozen trunk pass, then every head on the same cache and the same labels."""
    with torch.no_grad():
        cache = Cache.from_trunk(trunk(demo["image"], demo["words"], demo["state"]), detach=True)
    return {kind: head.loss(cache, demo["state"], demo["actions"], step_generator(seed, step, demo["state"].device))
            for kind, head in heads.items()}


def stage13_losses(model, cfg, demo, point, step):
    """Stages 1 and 3: the trunk on demonstration frames and pointing scenes; stage 3 adds the head's loss."""
    batch = joined(demo, point)
    out = model.trunk(batch["image"], batch["words"], batch["state"])
    p_loss, parts = trunk_pointing_loss(out, batch)
    losses = {"pointing": p_loss}
    if cfg.stage == 3:
        cache = Cache.from_trunk(out).first(demo["image"].shape[0])
        gen = step_generator(cfg.seed, step, demo["state"].device)
        losses["action"] = model.head.loss(cache, demo["state"], demo["actions"], gen)
    return losses, parts


# --- models, optimisers, schedule, average -----------------------------------------------------------------------------

def load_trunk(trunk, path):
    return load_trunk_state(trunk, torch.load(path, map_location="cpu", weights_only=False), f"--trunk {path}")


def resolve_model(cfg):
    """Fill size and stem: "auto" follows the --trunk checkpoint (small and patch without one); a value given
    explicitly that contradicts the --trunk checkpoint is refused, with the reason."""
    theirs = VLAConfig()
    if cfg.trunk:
        theirs = VLAConfig.from_run(torch.load(cfg.trunk, map_location="cpu", weights_only=False).get("config", {}))
    changes = {}
    for name in ("size", "stem"):
        value = getattr(cfg, name)
        if value == "auto":
            changes[name] = getattr(theirs, name)
        elif cfg.trunk and value != getattr(theirs, name):
            raise SystemExit(f"--trunk {cfg.trunk} is a {theirs.size} trunk with the {theirs.stem} stem; "
                             f"--{name} {value} contradicts it")
    return dataclasses.replace(cfg, **changes)


def build(cfg, config):
    """The modules of a stage, in a ModuleDict whose keys name them in the checkpoint: trunk, heads.<kind>, head."""
    trunk = make_trunk(config, cfg.seed)
    if cfg.trunk:
        load_trunk(trunk, cfg.trunk)
    if cfg.stage == 1:
        return nn.ModuleDict({"trunk": trunk})
    if cfg.stage == 2:
        trunk.requires_grad_(False)
        return nn.ModuleDict({"trunk": trunk, "heads": make_heads(config, cfg.seed, tuple(cfg.heads))})
    return nn.ModuleDict({"trunk": trunk, "head": make_head(cfg.head, config, cfg.seed)})


def trained_parts(model, cfg):
    """(name, module) pairs that each get their own optimiser and their own gradient clipping."""
    if cfg.stage == 1:
        return [("trunk", model["trunk"])]
    if cfg.stage == 2:
        return list(model["heads"].items())
    return [("policy", model)]


def make_optimizer(module, cfg, device):
    params = [p for p in module.parameters() if p.requires_grad]
    groups = [{"params": [p for p in params if p.dim() >= 2], "weight_decay": cfg.weight_decay},
              {"params": [p for p in params if p.dim() < 2], "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=cfg.lr, fused=device.type == "cuda")


def lr_factor(step, cfg):
    """Linear warm-up over the first 5% of the steps, then cosine decay to 0."""
    total = cfg.schedule_steps or cfg.steps
    warm = max(1, round(cfg.warmup_frac * total))
    if step < warm:
        return (step + 1) / warm
    return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warm) / max(1, total - warm))))


@torch.no_grad()
def update_average(average, model, step, decay):
    d = min(decay, (1 + step) / (10 + step))
    a = [p for p in average.parameters()]
    m = [p.detach().float() for p in model.parameters()]
    torch._foreach_lerp_(a, m, 1 - d)


# --- validation -----------------------------------------------------------------------------------------------------------

def val_batches(world, cfg, n_batches):
    """Fixed validation frames from data.py's val split (the same for every run): demo frames, pointing scenes."""
    demos = [world.demo_batch(batch_rng(VAL_SEED, "val_demo", j), cfg.demo_batch, split="val") for j in range(n_batches)]
    points = [world.pointing_batch(batch_rng(VAL_SEED, "val_point", j), cfg.demo_batch, split="val")
              if cfg.stage != 2 else None for j in range(n_batches)]  # stage 2 scores actions only
    return demos, points


@torch.no_grad()
def validate(average, cfg, world, device, n_batches, autocast):
    """Validation numbers on the averaged weights: pointing hits (stages 1, 3) and, per head, the loss and how often
    the planned commands equal the operator's (open loop: first command, whole chunk)."""
    demos, points = val_batches(world, cfg, n_batches)
    sums, counts = {}, {}

    def add(key, value, n=1):
        sums[key] = sums.get(key, 0.0) + float(value)
        counts[key] = counts.get(key, 0) + n

    for j, (demo_np, point_np) in enumerate(zip(demos, points)):
        demo, point = to_device(demo_np, device), to_device(point_np, device)
        with autocast():
            if cfg.stage in (1, 3):
                for name, part in (("demo", demo), ("scene", point)):
                    out = average["trunk"](part["image"], part["words"], part["state"])
                    hits = pointing_hits(*out.points[-1], part["badge_xy"], part["tray_xy"])
                    add(f"point_{name}_badge", hits[:, 0].sum(), hits.shape[0])
                    add(f"point_{name}_tray", hits[:, 1].sum(), hits.shape[0])
            if cfg.stage in (2, 3):
                out = average["trunk"](demo["image"], demo["words"], demo["state"])
                cache = Cache.from_trunk(out)
                heads = average["heads"].items() if cfg.stage == 2 else [(cfg.head, average["head"])]
                labels = unit_to_commands(demo["actions"])
                for kind, head in heads:
                    gen = step_generator(VAL_SEED, j, device, salt=1)
                    add(f"{kind}_loss", head.loss(cache, demo["state"], demo["actions"], gen))
                    plan = head.plan(cache, demo["state"], step_generator(VAL_SEED, j, device, salt=2),
                                     steps=cfg.flow_steps, decode="likely")
                    same = unit_to_commands(plan) == labels
                    add(f"{kind}_first_command", same[:, 0].all(dim=-1).sum(), same.shape[0])
                    add(f"{kind}_whole_chunk", same.all(dim=-1).all(dim=-1).sum(), same.shape[0])
    return {k: sums[k] / counts[k] for k in sums}


# --- records ----------------------------------------------------------------------------------------------------------------

def git_commit():
    if os.environ.get("CODE_COMMIT"):  # a rented job has no .git: stage.sh writes the commit into the environment
        return os.environ["CODE_COMMIT"]
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=HERE, capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def code_digest():
    """sha256 of every .py file and sprites.json in this folder, so a record names the exact code that ran."""
    files = sorted(list(HERE.glob("*.py")) + list(HERE.glob("sprites.json")))
    return {f.name: hashlib.sha256(f.read_bytes()).hexdigest()[:16] for f in files}


def hardware(device):
    info = {"python": sys.version.split()[0], "torch": torch.__version__, "numpy": np.__version__,
            "platform": platform.platform(), "cpu": platform.processor() or platform.machine(),
            "cpu_count": os.cpu_count(), "torch_threads": torch.get_num_threads(), "device": str(device)}
    if device.type == "cuda":
        info["gpu"] = torch.cuda.get_device_name(device)
        info["gpu_memory_gb"] = round(torch.cuda.get_device_properties(device).total_memory / 2 ** 30, 1)
    return info


# The exam's fingerprint, written before any training data existed (exam/SHA256SUMS) and locked by the lead. Every
# run refuses to start on another exam, and every RUN.json records the exam and the training files it actually read
# (hashed from disk at start, never copied from a constant: the training data may be regenerated, the exam may not).
LOCKED_EXAM_SHA256 = "ac0ad3e481e79e42a8a3448692ba0e15ff040ef131496470fb47d6945a4170fd"


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def data_fingerprint(manifests=True):
    """{exam_sha256, manifest_json_sha256, manifest_files_sha256}, from the files on disk now. Refuses (SystemExit) if
    the exam is not the locked one, if the manifests were built against another exam, or if a manifest file differs
    from the hash MANIFEST.json gives it."""
    from . import splits
    exam = splits.exam_digest()  # raises if exam.jsonl no longer matches its own recorded hash
    if exam != LOCKED_EXAM_SHA256:
        raise SystemExit(f"the exam's sha256 is {exam}, not the locked {LOCKED_EXAM_SHA256}: refusing to start")
    record = {"exam_sha256": exam}
    path = HERE / "manifests" / "MANIFEST.json"
    if manifests and path.exists():
        manifest = json.loads(path.read_text())
        if manifest.get("exam_sha256") != LOCKED_EXAM_SHA256:
            raise SystemExit(f"{path} was built against the exam {manifest.get('exam_sha256')}: refusing to start")
        files = {name: sha256_file(path.parent / name) for name in sorted(manifest.get("files", {}))}
        wrong = [name for name, digest in files.items() if digest != manifest["files"][name]]
        if wrong:
            raise SystemExit(f"manifest files differ from MANIFEST.json: {wrong}: refusing to start")
        record.update(manifest_json_sha256=sha256_file(path), manifest_files_sha256=files)
    return record


def write_json(path, obj):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    tmp.replace(path)


# --- the loop -----------------------------------------------------------------------------------------------------------------

def train(cfg, world=None, on_step=None):
    """Run (or resume) one stage. Returns the RUN.json record. on_step(step, losses) is a hook for the tests."""
    torch.set_num_threads(cfg.threads)
    device = torch.device(cfg.device if cfg.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    bf16 = cfg.precision == "bf16" or (cfg.precision == "auto" and device.type == "cuda")
    autocast = lambda: torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16)  # noqa: E731
    data_used = data_fingerprint(manifests=world is None)  # a custom world (the release set, tests) reads no manifest
    world = world or default_world()
    out_dir = Path(cfg.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = resolve_model(cfg)
    config = VLAConfig(size=cfg.size, stem=cfg.stem)

    model = build(cfg, config).to(device)
    average = copy.deepcopy(model).float().requires_grad_(False)
    parts = trained_parts(model, cfg)
    optimizers = {name: make_optimizer(module, cfg, device) for name, module in parts}
    curves, start_step, started = {"train": [], "val": []}, 0, time.time()
    ckpt_path = out_dir / "ckpt.pt"
    if ckpt_path.exists():  # resume
        state = torch.load(ckpt_path, map_location=device, weights_only=False)
        if any(state["config"].get(k, d) != getattr(cfg, k) for k, d in
               (("stage", None), ("seed", None), ("size", "base"), ("stem", "patch"))):
            raise SystemExit(f"{ckpt_path} belongs to another run (stage, seed, size or stem differ)")
        if state.get("data", data_used) != data_used:
            raise SystemExit(f"{ckpt_path} was trained on other data or another exam than is on disk now")
        model.load_state_dict(state["model"])
        average.load_state_dict(state["ema"])
        for name, opt in optimizers.items():
            opt.load_state_dict(state["optimizers"][name])
        curves, start_step = state["curves"], state["step"]
        print(f"[train] resumed {out_dir} at step {start_step}", flush=True)

    record = {"run": out_dir.name, "stage": cfg.stage, "seed": cfg.seed, "complete": False,
              "git_commit": git_commit(), "code_sha256": code_digest(), "data": data_used,
              "config": asdict(cfg), "model_config": asdict(config), "hardware": hardware(device),
              "parameters": {name: parameter_count(module) for name, module in model.items()},
              "precision": "bf16" if bf16 else "fp32"}

    def save(step, final=False):
        torch.save({"model": model.state_dict(), "ema": average.state_dict(), "step": step, "curves": curves,
                    "optimizers": {n: o.state_dict() for n, o in optimizers.items()}, "config": asdict(cfg),
                    "data": data_used},
                   str(ckpt_path) + ".tmp")
        os.replace(str(ckpt_path) + ".tmp", ckpt_path)
        record.update(curves=curves, step=step, complete=final)
        write_json(out_dir / "RUN.json", record)

    loader = torch.utils.data.DataLoader(
        Batches(world, cfg), batch_size=None, sampler=range(start_step, cfg.steps), num_workers=cfg.workers,
        pin_memory=device.type == "cuda", persistent_workers=False, prefetch_factor=4 if cfg.workers else None)
    model.train()
    window, wait_s, compute_s, timed_s, timed_steps = {}, 0.0, 0.0, 0.0, 0
    last_print, t_prev, step = time.time(), time.time(), start_step - 1
    for batch in loader:
        step = batch["step"]
        t_data = time.time()
        wait_s += t_data - t_prev
        demo, point = to_device(batch["demo"], device), to_device(batch["point"], device)
        for opt in optimizers.values():
            for g in opt.param_groups:
                g["lr"] = cfg.lr * lr_factor(step, cfg)
            opt.zero_grad(set_to_none=True)
        with autocast():
            if cfg.stage == 2:
                losses, extra = stage2_losses(model["trunk"], model["heads"], demo, cfg.seed, step), {}
                total = sum(losses.values())
            else:
                losses, extra = stage13_losses(model, cfg, demo, point, step)
                total = losses.get("action", 0) + cfg.point_weight * losses["pointing"]
        total.backward()
        for name, module in parts:
            nn.utils.clip_grad_norm_([p for p in module.parameters() if p.requires_grad], cfg.clip)
            optimizers[name].step()
        update_average(average, model, step, cfg.ema)
        if on_step:
            on_step(step, losses)
        for k, v in ({k: v.detach() for k, v in losses.items()} | extra).items():
            window[k] = window.get(k, 0.0) + v  # tensors: no GPU sync until the next log line
        window["_n"] = window.get("_n", 0) + 1
        done = step + 1
        if device.type == "cuda":
            torch.cuda.synchronize()  # so each step's time is its own (the record's speed numbers depend on it)
        now = time.time()
        compute_s += now - t_data
        if step - start_step >= cfg.timing_skip:  # a step's wall time: waiting for its batch plus computing it
            timed_s += now - t_prev
            timed_steps += 1
        if done % cfg.log_every == 0 or done == cfg.steps or now - last_print > 60:
            n = window.pop("_n")
            means = {k: round(float(v) / n, 5) for k, v in window.items()}  # the only host read of the losses
            row = {"step": done, "lr": cfg.lr * lr_factor(step, cfg), **means}
            curves["train"].append(row)
            rate = (done - start_step) / max(1e-9, now - started)
            shown = " ".join(f"{k}={v:.4f}" for k, v in means.items() if not k.startswith(("ce_", "l1_")))
            print(f"[train] stage {cfg.stage} step {done}/{cfg.steps} {shown} {rate:.2f} step/s"
                  f" eta {(cfg.steps - done) / max(rate, 1e-9) / 60:.1f} min", flush=True)
            window, last_print = {}, time.time()
        if cfg.val_every and done % cfg.val_every == 0 and done < cfg.steps:
            average.eval()
            curves["val"].append({"step": done, **validate(average, cfg, world, device, cfg.val_batches, autocast)})
            print(f"[val] step {done} {curves['val'][-1]}", flush=True)
        if done % cfg.ckpt_every == 0 and done < cfg.steps:
            save(done)
        if cfg.time_limit and time.time() - started > cfg.time_limit and done < cfg.steps:
            save(done)
            print(f"[train] time limit reached at step {done}; resume with the same command", flush=True)
            raise SystemExit(75)
        t_prev = time.time()

    final_step = step + 1
    average.eval()
    final = validate(average, cfg, world, device, cfg.val_batches, autocast) if cfg.val_batches else {}
    if cfg.stage in (1, 3) and cfg.point_eval:
        final.update(point_eval(average["trunk"], world, cfg, device, autocast))
    curves["val"].append({"step": final_step, **final})
    record["final"] = final
    record["times"] = {"started": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(started)),
                       "ended": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()),
                       "wall_s": round(time.time() - started, 1), "compute_s": round(compute_s, 1),
                       "data_wait_s": round(wait_s, 1),
                       "data_wait_fraction": round(wait_s / max(1e-9, wait_s + compute_s), 3),
                       "seconds_per_step": round(timed_s / timed_steps, 4) if timed_steps else None,
                       "timed_steps": timed_steps}
    save(final_step, final=True)
    print(f"[train] done: {json.dumps(record['final'])}", flush=True)
    return record


@torch.no_grad()
def point_eval(trunk, world, cfg, device, autocast, chunk=250):
    """SPEC §9 item 3's gate: within 5 on both axes, badge and tray, on fresh familiar scenes (data.py's val split):
    `point_eval` pointing scenes and as many demonstration frames."""
    hits = {}
    for name, draw in (("scene", world.pointing_batch), ("demo", world.demo_batch)):
        got = []
        for j in range(0, cfg.point_eval, chunk):
            part = to_device(draw(batch_rng(VAL_SEED, f"val_{'point' if name == 'scene' else 'demo'}", 10_000 + j),
                                  min(chunk, cfg.point_eval - j), split="val"), device)
            with autocast():
                out = trunk(part["image"], part["words"], part["state"])
            got.append(pointing_hits(*out.points[-1], part["badge_xy"], part["tray_xy"]).cpu())
        got = torch.cat(got)
        hits[f"eval_{name}_badge_within5"] = got[:, 0].float().mean().item()
        hits[f"eval_{name}_tray_within5"] = got[:, 1].float().mean().item()
        hits[f"eval_{name}_n"] = got.shape[0]
    return hits


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for f in TrainConfig.__dataclass_fields__.values():
        if f.name in ("extra",):
            continue
        default = f.default if f.default is not MISSING else None
        if f.name == "heads":
            parser.add_argument("--heads", nargs="+", default=list(HEADS), choices=HEADS)
        else:
            parser.add_argument(f"--{f.name.replace('_', '-')}", type=type(default), default=default)
    args = vars(parser.parse_args(argv))
    args["heads"] = tuple(args["heads"])
    return TrainConfig(**args)


def main(argv=None):
    cfg = parse(argv)
    if cfg.stage not in (1, 2, 3):
        raise SystemExit("--stage is 1, 2 or 3")
    if cfg.stage == 2 and not cfg.trunk:
        print("[train] warning: stage 2 without --trunk freezes an untrained trunk", flush=True)
    train(cfg)


if __name__ == "__main__":
    main()
