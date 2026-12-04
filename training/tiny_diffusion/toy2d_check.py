"""toy2d_check.py - the pin's yardsticks for the smiley: how R1's pin measured a run, importable (R2-R4 notebooks).

R1's pin (measure/r01_lines.py) judges every run with three things:
  the evaluation batch   4,096 draws from toy2d.EVAL_SEED, fixed: "prediction error" is the mean square's area on it
  the smiley rule        the share of the walked cloud that lands within 0.1 of a stroke (exact distance to each arc)
  the checkpoints        the pin's weights, one float64 state dict per checkpoint (records/r01/r01_lines_weights.json)

They live here, beside toy2d.py, for two reasons: r01_lines.py is a script that trains the whole ladder when it is
imported, and toy2d.py must stay byte-equal to the file the pin hashed (r01_lines.json, env.toy2dSha256).
tests/test_toy2d_check.py proves these functions give the record's numbers at every checkpoint.

R4 adds pico-faces' own sampler (its author's train/dit/sample.py, vendored): pico_faces_sample() loads it,
pico_walk() runs it on toy2d's net (tests/test_r04_notebook.py).
"""
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys

import torch

import toy2d

EVAL_N = 4096  # the evaluation batch's size (r1.train.eval_n)
NEAR = 0.1  # the smiley rule: a landing counts when it is within 0.1 of a stroke
RULE_K = 16  # ... after 16 Euler ticks from the fixed cloud (r1.replay.K)
INIT_SEED = 1  # torch.manual_seed before VelocityMLP(): the pin's update 0
RECORD = Path(__file__).resolve().parent / 'records' / 'r01'
PICO_SAMPLE = Path(__file__).resolve().parent / 'vendor' / 'pico_faces' / 'train' / 'dit' / 'sample.py'
F64 = torch.float64


def start_net(hidden=64):
    """The pin's starting net: torch.manual_seed(1), then VelocityMLP(hidden), cast exactly to float64."""
    torch.manual_seed(INIT_SEED)
    return toy2d.VelocityMLP(hidden).double()


def eval_batch(data, n=EVAL_N, seed=toy2d.EVAL_SEED):
    """The fixed evaluation batch: (z, t, v), each pair's blend, its time and its arrow v = eps - x0 (float64)."""
    index, eps, t = toy2d.batch_draws(seed, n, len(data))
    x0 = data[index].to(F64)
    return (1 - t[:, None]) * x0 + t[:, None] * eps, t, eps - x0


@torch.no_grad()
def prediction_error(net, batch):
    """The mean square's area on a fixed batch: |net(z, t) - v|^2, summed over x and y, averaged."""
    z, t, v = batch
    return ((net(z, t) - v) ** 2).sum(dim=1).mean().item()


def stroke_distances(points):
    """[N, 2] points -> [N, 4] exact distances to the face, the left eye, the right eye and the mouth (toy2d.STROKES)."""
    p = points.to(F64)
    out = []
    for cx, cy, r, start, end in toy2d.STROKES:
        d = p - torch.tensor([cx, cy], dtype=F64)
        on_circle = (d.norm(dim=1) - r).abs()
        if end - start >= 1:  # a full circle
            out.append(on_circle)
            continue
        turns = torch.atan2(d[:, 1], d[:, 0]) / (2 * math.pi) % 1.0
        inside = (turns >= start) & (turns <= end)  # beside the arc: the distance to the circle
        ends = torch.tensor([[cx + r * math.cos(2 * math.pi * a), cy + r * math.sin(2 * math.pi * a)]
                             for a in (start, end)], dtype=F64)
        to_end = (p[:, None, :] - ends[None]).norm(dim=2).min(dim=1).values  # past it: the distance to its nearer end
        out.append(torch.where(inside, on_circle, to_end))
    return torch.stack(out, dim=1)


def share_near(points, near=NEAR):
    """The smiley rule's share: the fraction of points within `near` of a stroke."""
    return (stroke_distances(points).min(dim=1).values <= near).double().mean().item()


def walk(net, cloud, k=RULE_K):
    """The cloud's k + 1 states, from t = 1 to t = 0 (toy2d.euler_sample): [k + 1, N, 2]."""
    path = [cloud]
    toy2d.euler_sample(net, cloud, k, path)
    return torch.stack(path)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pin_checkpoints(record=RECORD):
    """The pin's nets, {update: VelocityMLP} in float64, from the weights file, after checking its sha256 against the
    record (the pin's id is its first 8 hex digits)."""
    record = Path(record)
    meta = json.loads((record / 'r01_lines.json').read_text())
    weights = record / meta['weights']['file']
    assert sha256(weights) == meta['weights']['sha256'], f'{weights.name} is not the pin {meta["facts"]["r1.pin.id"]}'
    W = json.loads(weights.read_text())
    nets = {}
    for update, state in W['checkpoints'].items():
        net = start_net(W['hidden'])
        net.load_state_dict({k: torch.tensor(v, dtype=F64) for k, v in state.items()})
        nets[int(update)] = net
    return nets


def pico_faces_sample():
    """pico-faces' sampler module, its author's train/dit/sample.py (vendored), loaded as it is. The file puts its own
    folder on sys.path when it runs; that is undone, so nothing in pico-faces can shadow a module here."""
    before = list(sys.path)
    spec = importlib.util.spec_from_file_location('pico_faces_sample', PICO_SAMPLE)
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path[:] = before
    return module


def pico_walk(net, z, k, times=None, module=None):
    """pico-faces' euler_sample on its uniform_schedule(k): z <- z - (t - t_next)·v from t = 1 to 0, the landing.

    The author's file builds each tick's times in torch's default dtype (float32); `times` sets that dtype for the
    walk (z's dtype by default, so the float64 pin reads its arrows at float64 times)."""
    module = module or pico_faces_sample()
    before = torch.get_default_dtype()
    torch.set_default_dtype(times or z.dtype)
    try:
        return module.euler_sample(net, z, module.uniform_schedule(k))
    finally:
        torch.set_default_dtype(before)
