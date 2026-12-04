"""toy2d.py - the smiley: flow matching on dots you can see (R1-R4).

Everything here is 2-D, so every number is a dot on the page. It is DoodleFlow's recipe (flow.py) with
t = 0 the data and t = 1 the noise:

  pair      a smiley point x0 and a noise point ε ~ N(0, I)
  line      z_t = (1 - t)·x0 + t·ε
  arrow     ε - x0, the same all along the line
  training  a random pair, a random t (uniform here; R5 brings logit-normal), regress the arrow
  the miss  |net's arrow - the arrow|², summed over x and y (the area of the square on the gap), averaged over a batch
  walk back z <- z - (t - t_next)·v, from t = 1 to t = 0 in K equal steps (Euler)

The net is a 3 -> 64 -> 64 -> 64 -> 2 SiLU MLP on [x, y, t], the same toy net as Tiny TTS's flow-matching
lesson, so both courses can share one small engine.

[S], the followed object, is dot 7: the point with index 7 of the seed-1 noise cloud, noise_cloud(SEED)[DOT].
R1 joins it to smiley point 7 to draw one training line; R3 and R4 follow it from the noise to the smiley.

Every random number comes from rfnoise's PCG32, so one seed gives the same numbers here, in the browser and on a Pi:
- sampling noise is its centred floats, (int + 6) / 4096, read as x0, y0, x1, y1, ... (noise_cloud);
- training batches are its stream too (batch_draws: per update, in order, the smiley indices, the noise and the
  times), so the Lab's TS engine, R2's notebook and R1's pin (measure/r01_lines.py) train on identical batches.
"""
import math

import numpy as np
import torch
from torch import nn

import rfnoise

SEED = 1  # the replay cloud's seed: noise_cloud(SEED)
TRAIN_SEED = 2  # the training batches' PCG32 stream (train's default)
EVAL_SEED = 3  # the fixed evaluation batch's stream (R1's "prediction error")
DOT = 7
# The smiley's strokes, each an arc: centre x, centre y, radius, start and end angle in turns (1 turn = 360°).
STROKES = (
    (0.0, 0.0, 2.0, 0.25, 1.25),  # the face: a full circle, from the top, anticlockwise
    (-0.7, 0.7, 0.25, 0.25, 1.25),  # the left eye
    (0.7, 0.7, 0.25, 0.25, 1.25),  # the right eye
    (0.0, 0.2, 1.2, 0.55, 0.95),  # the mouth: the lower part of a circle
)


def smiley(n=2000):
    """n points evenly spaced along the strokes (by length), in a fixed order: [n, 2] float32.

    No randomness: point i is the same point every time, in every language.
    """
    lengths = [2 * math.pi * r * (end - start) for _, _, r, start, end in STROKES]
    spacing = sum(lengths) / n
    points, stroke, before = [], 0, 0.0  # `before`: the length of the strokes already passed
    for i in range(n):
        s = (i + 0.5) * spacing  # how far along all the strokes this point sits
        while s - before > lengths[stroke]:
            before += lengths[stroke]
            stroke += 1
        cx, cy, r, start, end = STROKES[stroke]
        angle = 2 * math.pi * (start + (end - start) * (s - before) / lengths[stroke])
        points.append((cx + r * math.cos(angle), cy + r * math.sin(angle)))
    return torch.tensor(points, dtype=torch.float32)


def noise_cloud(seed, n):
    """n noise points from rfnoise: [n, 2], the k-th point being centred normals 2k and 2k+1 of the seed's stream."""
    normals = rfnoise.float_normals(seed, 2 * n)
    return torch.from_numpy(normals).reshape(n, 2)


class VelocityMLP(nn.Module):
    """(points z, times t) -> arrows: [B, 2], [B] -> [B, 2]. About 8.7k parameters."""

    def __init__(self, hidden=64):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(3, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, 2),
        )

    def forward(self, z, t):
        return self.layers(torch.cat([z, t[:, None]], dim=1))


def batch_draws(rng, batch, n_data=2000):
    """One update's random draws from a PCG32 stream, in this order (the TS engine draws the same):

      index  batch smiley indices, floor(u32 · n_data / 2³²)
      eps    2·batch centred CLT-12 normals (the cloud's bell), point k = normals 2k and 2k + 1
      t      batch times, u32 / 2³², uniform in [0, 1)

    rng: an rfnoise.PCG32 (its stream continues) or a seed (a new stream). Returns index [B] (long), eps [B, 2] and
    t [B] (float64; both exact: CLT-12 floats and u32 / 2³² need no rounding).
    """
    rng = rng if isinstance(rng, rfnoise.PCG32) else rfnoise.PCG32(rng)
    index = (rng.u32s(batch).astype(np.uint64) * np.uint64(n_data)) >> np.uint64(32)
    eps = rfnoise.float_normals(rng, 2 * batch).astype(np.float64).reshape(batch, 2)
    t = rng.u32s(batch).astype(np.float64) / 2.0 ** 32
    return torch.from_numpy(index.astype(np.int64)), torch.from_numpy(eps), torch.from_numpy(t)


def fm_loss(net, data, batch, rng):
    """One batch of flow matching: the miss |net(z_t, t) - (eps - x0)|², summed over x and y, averaged over the batch.

    The draws come from batch_draws(rng, ...): the smiley points, the noise points, the times. The batch is
    computed in data's dtype (float32 by default; R1's pin passes float64).
    """
    index, eps, t = batch_draws(rng, batch, len(data))
    x0 = data[index]  # the pair: a smiley point ...
    eps, t = eps.to(data.dtype), t.to(data.dtype)  # ... a noise point, and the time
    zt = (1 - t[:, None]) * x0 + t[:, None] * eps  # the blend: a point on their line
    target = eps - x0  # the arrow
    return ((net(zt, t) - target) ** 2).sum(dim=1).mean()  # the square's area, averaged


def train(net, data, steps=2000, batch=256, lr=3e-3, seed=TRAIN_SEED, callback=None):
    """Adam on fm_loss for a fixed number of steps; returns every step's loss. Seconds on a CPU.

    Every batch comes from one rfnoise PCG32 stream seeded `seed`, drawn in batch_draws' order, so the Lab's TS
    engine, R2's notebook and R1's pin consume identical batches. The starting weights are the caller's
    (torch.manual_seed before building the net). callback(update, net), if given, is called before the first update
    (update 0) and after every update, for checkpoints.
    """
    rng = rfnoise.PCG32(seed)
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)  # betas 0.9 / 0.999, eps 1e-8
    losses = []
    if callback is not None:
        callback(0, net)
    for step in range(steps):
        loss = fm_loss(net, data, batch, rng)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        if callback is not None:
            callback(step + 1, net)
    return losses


@torch.no_grad()
def euler_sample(net, z, k, path=None):
    """Walk the points z from t = 1 (noise) to t = 0 in k equal steps: z <- z - (t - t_next)·v.

    net: anything that maps (points [B, 2], times [B]) to arrows. path: if a list, gets every state.
    """
    for i in range(k):
        t, t_next = 1 - i / k, 1 - (i + 1) / k
        z = z - (t - t_next) * net(z, torch.full((len(z),), t, dtype=z.dtype))
        if path is not None:
            path.append(z)
    return z


def ideal_velocity(z, t, data):
    """The best arrow field this data allows, in closed form (R3's crossroads average). t: one number in (0, 1].

    A point z at time t could sit on the line from any data point x_i; each x_i is weighted by how likely
    its line passes there (a Gaussian of width t around (1 - t)·x_i), and the ideal arrow is the weighted
    average of their arrows (z - x_i) / t. At t = 1 every weight is equal, so the arrow is z - mean(data):
    one Euler step from pure noise lands every point on the data mean (one_step_answer).
    """
    squared = ((z[:, None, :] - (1 - t) * data[None]) ** 2).sum(dim=-1)  # [B, n]
    weights = torch.softmax(-squared / (2 * t * t), dim=1)
    return (z - weights @ data) / t


def one_step_answer(data):
    """Where one big step of the ideal field takes any noise point: the mean of the data."""
    return data.mean(dim=0)


@torch.no_grad()
def endpoint_error(net, z, k, reference_k=512):
    """Mean distance between where k Euler steps land and where reference_k steps land, from the same z.

    Euler holds each arrow until the next tick, so on a curved path it can land inside or outside the bend; the
    error shrinks as k grows (R3).
    """
    reference = euler_sample(net, z, reference_k)
    return (euler_sample(net, z, k) - reference).norm(dim=1).mean().item()
