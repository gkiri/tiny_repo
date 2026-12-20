"""Train one of the three models on the row files (SPEC section 4).

    python3 train.py --model troupe --data DATA --out runs/troupe-s1 --seed 1 --tokens 400e6 --lr 1.2e-3

One run, one card. The seed sets the start and the row order; the same seed gives every model the
same rows in the same order. fp16 with a GradScaler on a GPU (the router stays float32), AdamW
(0.9, 0.95), weight decay on matrices only, gradient clip 1.0, 3% warm-up, cosine to a tenth.

Writes into --out: log.jsonl (one line per progress print and per validation check), ckpt.pt (the
whole state, every --ckpt-minutes and at the end; the run resumes from it exactly), final.pt (the
weights), final.json (the record: commit, seeds, data hashes, versions, card, last check).
--data synthetic makes small rows that follow the file contract, for smoke tests.
"""
import argparse, hashlib, json, math, os, platform, subprocess, sys, time
from dataclasses import asdict

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fast  # noqa: E402
from evaluate import evaluate, split_arrays  # noqa: E402
from model import CONFIGS, DRAW, END, SCENE, TUNE, build, count_params, lm_loss  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
WINDOW = 512


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=sorted(CONFIGS), required=True)
    ap.add_argument("--data", required=True, help="folder with {train,val}.{tokens,doc,craft}.npy, or 'synthetic'")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--tokens", type=float, default=None, help="positions to train on (rows x 512); or use --steps")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--rows", type=int, default=64, help="rows a step")
    ap.add_argument("--lr", type=float, default=1.2e-3, help="peak rate")
    ap.add_argument("--alpha", type=float, default=0.02, help="balance loss weight (troupe)")
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--warmup", type=float, default=0.03)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--precision", choices=["fp16", "fp32"], default="fp16", help="fp16 autocast needs a GPU")
    ap.add_argument("--design", choices=fast.DESIGNS, default="sorted", help="mixture layer (fast.py)")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--checks", type=int, default=10, help="validation checks, evenly spaced, plus step 0")
    ap.add_argument("--check-steps", default=None, help="explicit comma list of steps to check instead")
    ap.add_argument("--eval-rows", type=int, default=None, help="validation rows per check (all if unset)")
    ap.add_argument("--ckpt-minutes", type=float, default=20.0)
    ap.add_argument("--time-limit", type=float, default=None, help="seconds; stop cleanly (checkpoint) before it")
    ap.add_argument("--print-seconds", type=float, default=30.0)
    ap.add_argument("--resume", default=None, help="checkpoint to start from (default: OUT/ckpt.pt if present)")
    ap.add_argument("--stop-at", type=int, default=None, help="stop (and checkpoint) after this step; for tests")
    ap.add_argument("--shrink", default=None, help="model overrides for tests, e.g. d=32,layers=2,heads=4,hidden=16")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--keep-steps", default=None, help="comma list of steps whose weights are kept as 16-bit files")
    ap.add_argument("--final-f16", action="store_true", help="also keep the final weights as a 16-bit file")
    ap.add_argument("--abort-broken", action="store_true", help="stop a run as soon as it is broken (SPEC 4)")
    ap.add_argument("--drop-ckpt", action="store_true", help="delete ckpt.pt (optimiser state) once the run is over")
    ap.add_argument("--extra", default="{}", help="JSON written into the log and the record (names, hashes)")
    return ap.parse_args(argv)


# ----------------------------------------------------------------------------------------- data
def row_order(seed, epoch, n):
    """The order rows are read in: a fixed shuffle per (seed, epoch), the same for every model."""
    return np.random.default_rng([seed, epoch]).permutation(n)


class Stream:
    """Step s reads rows s*R .. s*R+R-1 of the seeded order; a new shuffle starts each epoch."""

    def __init__(self, arrays, seed, rows):
        self.arrays, self.seed, self.rows, self.n = arrays, seed, rows, len(arrays[0])
        self.orders = {}

    def indices(self, step):
        pos = np.arange(step * self.rows, (step + 1) * self.rows)
        out = np.empty(self.rows, dtype=np.int64)
        for epoch in np.unique(pos // self.n):
            if epoch not in self.orders:
                self.orders = {epoch: row_order(self.seed, int(epoch), self.n)}  # keep one order in memory
            sel = pos // self.n == epoch
            out[sel] = self.orders[epoch][pos[sel] % self.n]
        return out


def upload(x, device):
    """A numpy batch onto the device. Pinned memory lets the copy run without waiting for the GPU."""
    t = torch.from_numpy(x)
    return t.pin_memory().to(device, non_blocking=True) if device.type == "cuda" else t


def char_id(c):
    """Newline is 8, then the 95 printable ASCII characters in code order (SPEC section 2)."""
    return 8 if c == "\n" else 9 + ord(c) - 32


def make_synthetic(folder, n_train=2048, n_val=128, seed=0, vocab=4096):
    """Rows that follow the file contract (scenes with doodles, lone doodles, tunes), with learnable
    structure: scene text is a noisy number chain, the doodle depends on the scene's last token, tunes
    repeat short figures. Only for smoke tests and timing; it says nothing about the real data."""
    rng = np.random.default_rng(seed)
    letters = [char_id(c) for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"]
    comma, notes = char_id(","), [char_id(c) for c in "ABCDEFGabcdefg"]
    header = [char_id(c) for c in "M:6/8\nK:D\n"]
    bar = char_id("|")

    def doodle(key):
        n = int(rng.integers(8, 160))
        out = [letters[(key * (i + 3) + i * i) % 52] for i in range(n)]
        for j in range(int(rng.integers(0, 4))):
            out[int(rng.integers(1, n))] = comma
        return out

    def document():
        kind = rng.random()
        if kind < 0.25:                                   # a tune
            body, fig = [], [notes[int(x)] for x in rng.integers(0, 14, 6)]
            for _ in range(int(rng.integers(4, 30))):
                body += fig[: int(rng.integers(3, 7))] + [bar]
            toks = [TUNE] + header + body[:490] + [END]
            return toks, [3] * len(toks)
        draw = doodle(int(rng.integers(0, 24)))
        if kind < 0.32:                                   # a doodle alone
            toks = [DRAW] + draw + [END]
            return toks, [2] * len(toks)
        t, text = int(rng.integers(104, vocab)), []
        for _ in range(int(rng.integers(30, 200))):
            text.append(t)
            t = 104 + (t * 31 + 7 + int(rng.integers(0, 3))) % (vocab - 104)
        draw = doodle(text[-1] % 24)
        toks = [SCENE] + text + [DRAW] + draw[: WINDOW - len(text) - 3] + [END]
        return toks, [1] * (len(text) + 1) + [2] * (len(toks) - len(text) - 1)

    def rows(n):
        tokens = np.zeros((n, WINDOW), np.uint16)
        doc = np.zeros((n, WINDOW), np.uint8)
        craft = np.zeros((n, WINDOW), np.uint8)
        pending = None
        for r in range(n):
            at, number = 0, 0
            while True:
                pending = pending or document()
                toks, crafts = pending
                if at + len(toks) > WINDOW:
                    if at == 0:
                        pending = None
                        continue
                    break
                number += 1
                tokens[r, at:at + len(toks)] = toks
                doc[r, at:at + len(toks)] = number
                craft[r, at:at + len(toks)] = crafts
                at += len(toks)
                pending = None
        return tokens, doc, craft

    os.makedirs(folder, exist_ok=True)
    # a stand-in alphabet so sample writers can print text: specials, the 96 characters, then made-up
    # lowercase words " b", " c", ... for the 3,992 merge ids (scene text ends on one: the "guest")
    word = lambda i: " " + "".join(chr(97 + int(c, 26)) for c in np.base_repr(i, 26).lower())
    vocab_list = ["<pad>", "<scene>", "<draw>", "<tune>", "<end>", "<5>", "<6>", "<7>", "\n"]
    vocab_list += [chr(c) for c in range(32, 127)] + [word(i) for i in range(1, vocab - 103)]
    with open(os.path.join(folder, "vocab.json"), "w") as f:
        json.dump(vocab_list, f)
    for split, n in (("train", n_train), ("val", n_val)):
        for kind, arr in zip(("tokens", "doc", "craft"), rows(n)):
            np.save(os.path.join(folder, f"{split}.{kind}.npy"), arr)
    with open(os.path.join(folder, "meta.json"), "w") as f:
        json.dump({"synthetic": True, "seed": seed, "n_train": n_train, "n_val": n_val}, f)
    return folder


def sha256(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                return h.hexdigest()
            h.update(b)


def data_hashes(folder):
    names = [f"{s}.{k}.npy" for s in ("train", "val") for k in ("tokens", "doc", "craft")]
    names += [n for n in ("meta.json", "vocab.json", "merges.txt") if os.path.exists(os.path.join(folder, n))]
    return {n: sha256(os.path.join(folder, n)) for n in names}


# ----------------------------------------------------------------------------------------- record
def commit():
    """The code's commit: from the job's MANIFEST.json if this is a bundled copy, else from git."""
    manifest = os.path.join(HERE, "MANIFEST.json")
    if os.path.exists(manifest):
        with open(manifest) as f:
            return json.load(f).get("commit", "unknown")
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=HERE, capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "."], cwd=HERE, capture_output=True, text=True).stdout
        return sha + ("+dirty" if dirty.strip() else "") if sha else "unknown"
    except OSError:
        return "unknown"


def environment():
    env = {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
           "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
           "host": platform.node(), "cpus": os.cpu_count()}
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        env["card"] = {"name": p.name, "memory_gb": round(p.total_memory / 2**30, 2),
                       "capability": f"{p.major}.{p.minor}",
                       "visible": os.environ.get("CUDA_VISIBLE_DEVICES")}
    else:
        env["card"] = {"name": "cpu"}
    return env


# ----------------------------------------------------------------------------------------- the run
def rate(step, total, peak, warmup):
    """Linear warm-up over the first 3% of steps, then cosine from the peak down to a tenth of it."""
    w = max(1, round(warmup * total))
    if step < w:
        return peak * (step + 1) / w
    t = (step - w) / max(1, total - w - 1)
    return peak * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, t))))


def optimiser(model, a, device):
    decay = [p for p in model.parameters() if p.dim() >= 2]       # matrices: embedding, attention, experts, router
    rest = [p for p in model.parameters() if p.dim() < 2]         # the norms' gains
    kw = {"fused": True} if device.type == "cuda" else {}
    return torch.optim.AdamW([{"params": decay, "weight_decay": a.wd}, {"params": rest, "weight_decay": 0.0}],
                             lr=a.lr, betas=(0.9, 0.95), eps=1e-8, **kw)


def overrides(text):
    out = {}
    for item in (text or "").split(","):
        if item:
            k, v = item.split("=")
            out[k] = float(v) if "." in v else int(v)
    return out


SETTLE = 100   # skipped steps before this are the GradScaler finding its scale


def broken(ce, skipped, total):
    """SPEC 4: a run is broken by a non-finite loss, or by more than 1% of its steps skipped after step 100.
    ce, skipped: the per-step trace so far. Returns the reason, or None."""
    if not bool(torch.isfinite(ce).all()):
        return "non-finite loss"
    late = int(skipped[SETTLE:].sum())
    if late > 0.01 * total:
        return f"{late} steps skipped after step {SETTLE} (more than 1% of {total})"
    return None


def make_step(runner, opt, scaler, alpha, clip, fp16):
    """One optimiser step on one batch: (cross-entropy, balance per layer, gradient norm), no waiting."""
    params = [p for g in opt.param_groups for p in g["params"]]
    device_type = params[0].device.type

    def one_step(tokens, doc, lr):
        for g in opt.param_groups:
            g["lr"] = lr
        with torch.autocast(device_type=device_type, dtype=torch.float16, enabled=fp16):
            logits, balance, _ = runner(tokens, doc)
            ce = lm_loss(logits, tokens, doc)
            loss = ce + alpha * balance.mean()
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        gnorm = torch.nn.utils.clip_grad_norm_(params, clip)      # non-finite => the scaler skips this step
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        return ce, balance, gnorm
    return one_step


def save_atomic(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def train(a):
    t_start = time.time()
    if a.threads:
        torch.set_num_threads(a.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fp16 = a.precision == "fp16" and device.type == "cuda"
    os.makedirs(a.out, exist_ok=True)
    if a.data == "synthetic":
        a.data = make_synthetic(os.path.join(a.out, "synthetic-data"))
    train_arrays, val_arrays = split_arrays(a.data, "train"), split_arrays(a.data, "val")
    stream = Stream(train_arrays, a.seed, a.rows)
    hashes = data_hashes(a.data)

    torch.manual_seed(a.seed)                                     # the start
    np.random.seed(a.seed)
    model = build(a.model, **overrides(a.shrink)).to(device)
    runner, note = fast.speed_up(model, a.design, a.compile)
    opt = optimiser(model, a, device)
    scaler = torch.amp.GradScaler("cuda", enabled=fp16)
    total = a.steps or math.ceil(a.tokens / (a.rows * WINDOW))
    checks = sorted({int(s) for s in a.check_steps.split(",")} if a.check_steps else
                    {0, total} | {round(total * i / a.checks) for i in range(1, a.checks)})
    is_mixture = bool(model.mixture_layers())
    alpha = a.alpha if is_mixture else 0.0
    extra = json.loads(a.extra)
    keeps = sorted({int(s) for s in a.keep_steps.split(",")} if a.keep_steps else set())

    # Everything the loop needs to continue exactly where a checkpoint left it.
    step = 0
    counters = {"positions": 0, "real_tokens": 0, "targets": 0, "train_seconds": 0.0}
    trace = {"ce": torch.zeros(total, device=device), "gnorm": torch.zeros(total, device=device),
             "skipped": torch.zeros(total, dtype=torch.bool, device=device)}   # per step, filled without waiting
    ckpt_path = os.path.join(a.out, "ckpt.pt")
    resume = a.resume or (ckpt_path if os.path.exists(ckpt_path) else None)
    log = open(os.path.join(a.out, "log.jsonl"), "a")

    def write(rec):
        log.write(json.dumps(rec) + "\n")
        log.flush()

    if resume:
        state = torch.load(resume, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        scaler.load_state_dict(state["scaler"])
        step, counters = state["step"], state["counters"]
        trace = {k: v.to(device) for k, v in state["trace"].items()}
        torch.set_rng_state(state["rng"]["torch"])
        if device.type == "cuda" and state["rng"].get("cuda") is not None:
            torch.cuda.set_rng_state(state["rng"]["cuda"])
        write({"event": "resume", "from": os.path.abspath(resume), "step": step, "wall": time.time()})

    def checkpoint():
        save_atomic({"config": asdict(model.cfg), "model": model.state_dict(), "opt": opt.state_dict(),
                     "scaler": scaler.state_dict(), "step": step, "counters": counters,
                     "trace": {k: v.cpu() for k, v in trace.items()}, "args": vars(a),
                     "rng": {"torch": torch.get_rng_state(),
                             "cuda": torch.cuda.get_rng_state() if device.type == "cuda" else None}}, ckpt_path)
        with open(os.path.join(a.out, "progress.json"), "w") as f:      # read without loading the checkpoint
            json.dump({"step": step, "total": total, "wall": time.time()}, f)

    def weights16(path):
        """The weights as 16-bit numbers (half the size; float32 stays in final.pt for measuring)."""
        save_atomic({"config": asdict(model.cfg), "step": step, "seed": a.seed, "extra": extra,
                     "model": {k: v.detach().half().cpu() for k, v in model.state_dict().items()}}, path)

    def keep():
        path = os.path.join(a.out, "weights", f"step_{step:06d}.f16.pt")
        if step in keeps and not os.path.exists(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
            weights16(path)

    def check():
        t0 = time.time()
        res = evaluate(model, val_arrays, a.eval_rows, a.rows, device, fp16=fp16)
        res.update(event="check", step=step, positions=counters["positions"], eval_seconds=round(time.time() - t0, 2))
        write(res)
        print(f"  check step {step}: macro {res['macro']:.4f} " +
              " ".join(f"{k} {v:.3f}" for k, v in res["loss"].items()) +
              (f" | balance {np.mean(res['routing']['balance']):.3f} busiest {max(res['routing']['busiest']):.3f}"
               f" silent {sum(res['routing']['silent'])}" if "routing" in res else ""), flush=True)
        return res

    write({"event": "start", "step": step, "total": total, "args": vars(a), "note": note, "wall": time.time(),
           "data": hashes, "extra": extra})
    print(f"[train] {a.model} seed {a.seed} on {device} ({'fp16' if fp16 else 'fp32'}, {note}) steps {step}->{total}"
          f" rows {a.rows} lr {a.lr} alpha {alpha} wd {a.wd}", flush=True)

    reserve, last_check, stop_reason, why_broken = 30.0, None, "done", None
    keep()                                                        # step 0: the start, if it is kept
    if step == 0 and 0 in checks:
        last_check = check()
        reserve = max(reserve, 2 * last_check["eval_seconds"] + 20)
    one_step = make_step(runner, opt, scaler, alpha, a.clip, fp16)
    ce_acc = torch.zeros((), device=device)
    bal_acc = torch.zeros(model.cfg.layers, device=device)
    n_acc = pos_acc = real_acc = 0
    t_ckpt = t_print = time.time()
    paused = 0.0                                                  # seconds spent on checks and checkpoints
    model.train()
    while step < total:
        if a.time_limit and time.time() - t_start > a.time_limit - reserve:
            stop_reason = "time limit"
            break
        if a.stop_at is not None and step >= a.stop_at:
            stop_reason = "stop-at"
            break
        idx = stream.indices(step)
        tok_np, doc_np = (np.asarray(x[idx], dtype=np.int64) for x in train_arrays[:2])
        tokens, doc = (upload(x, device) for x in (tok_np, doc_np))
        lr = rate(step, total, a.lr, a.warmup)
        ce, balance, gnorm = one_step(tokens, doc, lr)

        trace["ce"][step] = ce.detach().float()
        trace["gnorm"][step] = gnorm.detach().float()
        trace["skipped"][step] = ~torch.isfinite(gnorm.detach())
        ce_acc += ce.detach().float()
        bal_acc += balance.detach().float()
        real = int((doc_np != 0).sum())
        counters["positions"] += doc_np.size
        counters["real_tokens"] += real
        counters["targets"] += int(((doc_np[:, 1:] == doc_np[:, :-1]) & (doc_np[:, :-1] != 0)).sum())
        n_acc, pos_acc, real_acc = n_acc + 1, pos_acc + doc_np.size, real_acc + real
        step += 1
        keep()

        now = time.time()
        if now - t_print >= a.print_seconds or step == total or step in checks:
            span = max(1e-9, now - t_print - paused)
            counters["train_seconds"] += span
            skipped = int(trace["skipped"][:step].sum())
            rec = {"event": "train", "step": step, "ce": (ce_acc / n_acc).item(), "lr": lr,
                   "balance": (bal_acc / n_acc).tolist() if is_mixture else None,
                   "gnorm": trace["gnorm"][step - 1].item(), "scale": scaler.get_scale() if fp16 else 1.0,
                   "skipped": skipped, "positions": counters["positions"], "real_tokens": counters["real_tokens"],
                   "positions_per_s": pos_acc / span, "real_per_s": real_acc / span,
                   "train_seconds": counters["train_seconds"], "wall": now,
                   "peak_gb": torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else None}
            write(rec)
            eta = (total - step) * span / n_acc / 60
            print(f"[{now - t_start:6.0f}s] step {step}/{total} ce {rec['ce']:.4f}" +
                  (f" bal {np.mean(rec['balance']):.3f}" if is_mixture else "") +
                  f" lr {lr:.2e} gnorm {rec['gnorm']:.3f} | {pos_acc / span / 1e3:.1f}k pos/s"
                  f" {real_acc / span / 1e3:.1f}k real/s | skipped {skipped} | eta {eta:.1f} min", flush=True)
            ce_acc.zero_()
            bal_acc.zero_()
            n_acc = pos_acc = real_acc = 0
            t_print, paused = time.time(), 0.0
            why_broken = broken(trace["ce"][:step], trace["skipped"][:step], total)
            if why_broken and a.abort_broken:
                print(f"  broken at step {step}: {why_broken}", flush=True)
                stop_reason = "broken"
                break
        t_pause = time.time()
        if step in checks:
            last_check = check()
            reserve = max(reserve, 2 * last_check["eval_seconds"] + 20)
        if time.time() - t_ckpt > a.ckpt_minutes * 60:
            checkpoint()
            t_ckpt = time.time()
        paused += time.time() - t_pause

    if n_acc:
        counters["train_seconds"] += max(0.0, time.time() - t_print - paused)
    trace_cpu = {k: v[:step].cpu() for k, v in trace.items()}
    why_broken = broken(trace_cpu["ce"], trace_cpu["skipped"], total)
    over = step == total or stop_reason == "broken"
    if not (over and a.drop_ckpt):
        checkpoint()
    record = {"model": a.model, "seed": a.seed, "step": step, "total": total, "stopped": stop_reason,
              "commit": commit(), "data": os.path.abspath(a.data), "data_sha256": hashes, "note": note,
              "precision": "fp16" if fp16 else "fp32", "args": vars(a), "config": asdict(model.cfg),
              "params": dict(zip(("stored", "awake"), count_params(model))), "counters": counters,
              "last_check": last_check, "environment": environment(),
              "skipped_steps": torch.nonzero(trace_cpu["skipped"]).flatten().tolist(),
              "broken": why_broken, "extra": extra,
              "kept": sorted(os.listdir(os.path.join(a.out, "weights"))) if os.path.isdir(os.path.join(a.out, "weights")) else [],
              "peak_gb": torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else None,
              "wall_seconds": time.time() - t_start}
    if step == total:
        save_atomic({"config": asdict(model.cfg), "model": model.state_dict(), "record": record},
                    os.path.join(a.out, "final.pt"))
        if a.final_f16:
            weights16(os.path.join(a.out, "final.f16.pt"))
    with open(os.path.join(a.out, "final.json" if step == total else "stopped.json"), "w") as f:
        json.dump(record, f, indent=1)
    if step == total and os.path.exists(os.path.join(a.out, "stopped.json")):
        os.remove(os.path.join(a.out, "stopped.json"))           # an earlier session's stop; final.json says it all
    if over and a.drop_ckpt:
        for name in ("ckpt.pt", "progress.json"):
            if os.path.exists(os.path.join(a.out, name)):
                os.remove(os.path.join(a.out, name))
    write({"event": "end", **{k: record[k] for k in ("step", "stopped", "counters", "wall_seconds")}})
    log.close()
    return record, model, trace_cpu


if __name__ == "__main__":
    rec, _, _ = train(parse())
    print(json.dumps({k: rec[k] for k in ("model", "seed", "step", "stopped", "wall_seconds")}))
