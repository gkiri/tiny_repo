"""The live router toy (module X5, with X6's balance switch): a tiny mixture trained from scratch, written to be read.

    python3 toy_router.py                 # the 20 fixed starts, four ways; prints the table, writes the record
    python3 toy_router.py --fixture F     # also writes the parity fixture the browser test reads

exp is the same to the last bit everywhere (exp_portable: fdlibm's, as V8 ports it, in + - * / only): PyTorch's own and
every browser's Math.exp differ in the last bit, and over thousands of steps such bits flip top-two choices. forward()
therefore gives the page's numbers bit for bit at any state; the steps still differ by rounding (PyTorch's gradients
against the page's hand-written ones). The plain twin (route_plain, step_plain, run_plain) is the page's engine in plain
Python floats: its runs are the page's, bit for bit.

The job: one bent curve made of four straight pieces (it joins five corners). The mixture: four experts, each a straight
line (a slope and a height), and a router that reads two numbers about each point, x and 1, and scores the four experts.
The rules are Troupe's own (model.py's `choose` and `balance_loss`):

    scores = U @ [x, 1]                  # one score per expert
    p = softmax(scores)
    keep the two largest p               # ties: the lower expert number
    a = p_kept / sum(p_kept)             # the two weights, adding to 1
    answer = a1 * line1(x) + a2 * line2(x)
    error = mean squared distance to the curve (+ alpha * balance, balance = 4 * sum_i f_i * p_i)

Everything learns by plain gradient descent from the same error (lines: rate 0.5, router: rate 2.0; the router's gradient
is smaller, a1 * a2 * (difference of the two answers), so it gets the larger step). PyTorch computes every gradient;
src/specimen/tiny-moe/lab/toyRouter.ts writes the same gradients by hand, and its test holds the two together.

Two facts follow from the rules, and the toy shows both:
  * the error only moves weight between the two chosen experts at a point (their two score gradients are equal and
    opposite); it says nothing at all about the experts that were not chosen;
  * so an expert that holds no seat anywhere gets no gradient: its line and its router row never change.

The starts (fixed before measuring): seeds 1 to 20. "even": router numbers uniform in +-0.05 (all four probabilities
within a few percent of 1/4), lines uniform in +-0.1. "lopsided": the same start, with 2 added to the router's
constant-input weight of experts 0 and 1, so those two take both seats everywhere. Ours, and labelled as ours.
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import balance_loss, choose  # noqa: E402  (the real model's rules, not a copy)

EXPERTS, AWAKE = 4, 2
CORNERS = [(-1.0, -0.5), (-0.5, 0.5), (0.0, -0.25), (0.5, 0.25), (1.0, -1.0)]   # slopes 2, -1.5, 1, -2.5
GENTLE = [(-1.0, -0.75), (-0.5, -0.5), (0.0, 0.0), (0.5, 0.75), (1.0, 1.75)]     # slopes 0.5, 1, 1.5, 2 (for comparison)
N_TRAIN, N_HELD = 48, 201
DATA_SEED = 2026
LR_LINES, LR_ROUTER = 0.5, 2.0
INIT_ROUTER, INIT_LINES = 0.05, 0.1
TILT, TILTED = 2.0, (0, 1)
ALPHA = 0.01
STEPS = 3000
SEEDS = list(range(1, 21))


# ---------------------------------------------------------------------------------------------------------------------
# exp, the same to the last bit as toyRouter.ts's portableExp and Node v24.20.0's Math.exp: fdlibm's e_exp.c as V8 ports
# it (src/base/ieee754.cc), with + - * / and comparisons only, and an exact scaling by a power of two. No math.exp here.
_HALF = (0.5, -0.5)
_LN2_HI = (6.93147180369123816490e-01, -6.93147180369123816490e-01)   # 0x3FE62E42 FEE00000
_LN2_LO = (1.90821492927058770002e-10, -1.90821492927058770002e-10)   # 0x3DEA39EF 35793C76
_INV_LN2 = 1.44269504088896338700e+00
_P1, _P2, _P3 = 1.66666666666666019037e-01, -2.77777777770155933842e-03, 6.61375632143793436117e-05
_P4, _P5 = -1.65339022054652515390e-06, 4.13813679705723846039e-08
_OVER, _UNDER = 7.09782712893383973096e+02, -7.45133219101941108420e+02
_E, _TWO_M1000 = 2.718281828459045, 9.33263618503218878990e-302      # V8 returns E exactly at x = 1
# fdlibm's tests on the high word of |x|, as the doubles they stand for (low word 0): 0x40862E42, above 0x3FD62E42,
# 0x3FF0A2B2, 0x3E300000
_BIG, _HALF_LN2, _ONEHALF_LN2, _TINY = 709.7822265625, 0.3465735912322998, 1.0397205352783203, 3.725290298461914e-9


def _pow2_table():
    """2**k for k from -1074 to 1024, by exact doubling and halving (index k + 1074)."""
    t = [0.0] * 2099
    v = 1.0
    for k in range(0, 1025):
        t[1074 + k] = v
        v *= 2.0
    v = 1.0
    for k in range(0, -1075, -1):
        t[1074 + k] = v
        v /= 2.0
    return t


_POW2 = _pow2_table()


def exp_portable(x):
    """exp(x) for one float, bit for bit the page's (toyRouter.ts portableExp)."""
    x = float(x)
    if x != x:
        return x + x
    xsb = 1 if x < 0 else 0
    ax = -x if xsb else x
    if ax >= _BIG:
        if ax == math.inf:
            return 0.0 if xsb else x
        if x > _OVER:
            return math.inf
        if x < _UNDER:
            return 0.0
    hi = lo = 0.0
    k = 0
    if ax >= _HALF_LN2:                                   # |x| > 0.5 ln2: x = k ln2 + r, |r| <= 0.5 ln2
        if ax < _ONEHALF_LN2:
            if x == 1.0:
                return _E
            hi, lo, k = x - _LN2_HI[xsb], _LN2_LO[xsb], 1 - xsb - xsb
        else:
            k = int(_INV_LN2 * x + _HALF[xsb])           # truncation toward zero, as C's (int)
            hi, lo = x - k * _LN2_HI[0], k * _LN2_LO[0]
        x = hi - lo
    elif ax < _TINY:
        return 1.0 + x
    t = x * x
    c = x - t * (_P1 + t * (_P2 + t * (_P3 + t * (_P4 + t * _P5))))
    if k == 0:
        return 1.0 - ((x * c) / (c - 2.0) - x)
    y = 1.0 - ((lo - (x * c) / (2.0 - c)) - hi)
    if k >= -1021:
        return y * 2.0 * _POW2[1074 + 1023] if k == 1024 else y * _POW2[1074 + k]
    return y * _POW2[1074 + k + 1000] * _TWO_M1000


_POW2_T = torch.tensor(_POW2, dtype=torch.float64)


def exp_tensor(x):
    """exp_portable on every element of a float64 tensor, with the same operations in the same order (no torch.exp)."""
    x = x.to(torch.float64)
    neg = x < 0
    ax = torch.where(neg, -x, x)
    sgn = torch.where(neg, -1.0, 1.0).to(torch.float64)
    reduce = ax >= _HALF_LN2
    mid = reduce & (ax < _ONEHALF_LN2)
    k_far = torch.trunc(_INV_LN2 * x + 0.5 * sgn)
    k = torch.where(reduce, torch.where(mid, sgn, k_far), torch.zeros_like(x))
    hi = torch.where(mid, x - _LN2_HI[0] * sgn, x - k * _LN2_HI[0])
    lo = torch.where(mid, _LN2_LO[0] * sgn, k * _LN2_LO[0])
    r = torch.where(reduce, hi - lo, x)
    t = r * r
    c = r - t * (_P1 + t * (_P2 + t * (_P3 + t * (_P4 + t * _P5))))
    y0 = 1.0 - ((r * c) / (c - 2.0) - r)
    y = 1.0 - ((lo - (r * c) / (2.0 - c)) - hi)
    kk = k.clamp(-1100, 1100).to(torch.int64)
    normal = y * _POW2_T[(kk.clamp(-1021, 1023) + 1074)]
    normal = torch.where(kk == 1024, y * 2.0 * _POW2_T[1074 + 1023], normal)
    small = y * _POW2_T[(kk + 1000).clamp(-1074, 1024) + 1074] * _TWO_M1000
    out = torch.where(kk >= -1021, normal, small)
    out = torch.where(k == 0, y0, out)
    out = torch.where(ax < _TINY, 1.0 + x, out)
    out = torch.where(x == 1.0, torch.full_like(x, _E), out)
    out = torch.where(x > _OVER, torch.full_like(x, math.inf), out)
    out = torch.where(x < _UNDER, torch.zeros_like(x), out)
    return torch.where(x != x, x + x, out)


class _Exp(torch.autograd.Function):
    """exp_tensor forward; its slope is its own value, as exp's is."""

    @staticmethod
    def forward(ctx, x):
        y = exp_tensor(x)
        ctx.save_for_backward(y)
        return y

    @staticmethod
    def backward(ctx, grad):
        (y,) = ctx.saved_tensors
        return grad * y


def softmax(scores):
    """softmax over the last dimension, as the page computes it: exp(score - max), summed in expert order, divided."""
    e = _Exp.apply(scores - scores.detach().max(-1, keepdim=True).values)   # the max shift changes no slope
    total = e[..., 0]
    for i in range(1, e.shape[-1]):
        total = total + e[..., i]
    return e / total[..., None]


class Mulberry32:
    """A tiny seeded generator, the same in toyRouter.ts, so both start from identical numbers."""

    def __init__(self, seed):
        self.a = seed & 0xFFFFFFFF

    def next(self):
        self.a = (self.a + 0x6D2B79F5) & 0xFFFFFFFF
        t = self.a
        t = _imul(t ^ (t >> 15), t | 1)
        t = (t + _imul(t ^ (t >> 7), t | 61)) & 0xFFFFFFFF ^ t
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296


def _imul(a, b):
    return (a * b) & 0xFFFFFFFF


def curve(x, corners=CORNERS):
    """The bent curve: straight pieces between the corners."""
    y = torch.empty_like(x)
    for i in range(len(x)):
        xi = float(x[i])
        for (x0, y0), (x1, y1) in zip(corners, corners[1:]):
            if xi <= x1 or x1 == corners[-1][0]:
                y[i] = y0 + (xi - x0) * (y1 - y0) / (x1 - x0)
                break
    return y


def data(corners=CORNERS):
    """48 training points (fixed: the data seed never changes) and 201 evenly spaced held-out points."""
    g = Mulberry32(DATA_SEED)
    xt = torch.tensor(sorted(2 * g.next() - 1 for _ in range(N_TRAIN)), dtype=torch.float64)
    xh = torch.tensor([-1 + 2 * i / (N_HELD - 1) for i in range(N_HELD)], dtype=torch.float64)
    return xt, curve(xt, corners), xh, curve(xh, corners)


def start(seed, lopsided=False):
    """Router U [4, 2] (weights on x and on 1) and lines A [4, 2] (slope, height), from one seed."""
    g = Mulberry32(seed)
    U = torch.tensor([(2 * g.next() - 1) * INIT_ROUTER for _ in range(2 * EXPERTS)], dtype=torch.float64).view(EXPERTS, 2)
    A = torch.tensor([(2 * g.next() - 1) * INIT_LINES for _ in range(2 * EXPERTS)], dtype=torch.float64).view(EXPERTS, 2)
    if lopsided:
        for e in TILTED:
            U[e, 1] += TILT
    return U, A


def forward(U, A, x):
    """Probabilities, the chosen pair (first place first), their two weights, every line's answer, the mixture's answer."""
    scores = x[:, None] * U[:, 0] + U[:, 1]                   # [N, 4]: U @ [x, 1], one rounding at a time as the page
    p = softmax(scores)                                       # [N, 4]: exp_portable, the page's to the last bit
    top_p, chosen = choose(p, AWAKE)                          # model.py's rule
    a = top_p / top_p.sum(-1, keepdim=True)
    lines = x[:, None] * A[:, 0] + A[:, 1]                    # [N, 4]
    answer = (a * lines.gather(1, chosen)).sum(-1)
    return p, chosen, a, lines, answer


def loss_fn(U, A, x, y, alpha):
    p, chosen, a, _, answer = forward(U, A, x)
    mse = ((answer - y) ** 2).mean()
    balance, f = balance_loss(p, chosen, torch.ones(len(x), dtype=torch.bool))
    return mse + alpha * balance, mse, balance, f


def step(U, A, x, y, alpha, freeze_lines=False):
    """One step of plain gradient descent on the whole training set. Returns new (U, A) and the gradients."""
    U = U.clone().requires_grad_(True)
    A = A.clone().requires_grad_(True)
    total, _, _, _ = loss_fn(U, A, x, y, alpha)
    gU, gA = torch.autograd.grad(total, (U, A))
    with torch.no_grad():
        newU = U - LR_ROUTER * gU
        newA = A if freeze_lines else A - LR_LINES * gA
    return newU.detach(), newA.detach(), gU, gA


def held_out(U, A, xh, yh):
    with torch.no_grad():
        return float(((forward(U, A, xh)[4] - yh) ** 2).mean())


def seats(chosen):
    """Each expert's share of all seats (a point fills two)."""
    return (torch.bincount(chosen.reshape(-1), minlength=EXPERTS).double() / chosen.numel()).tolist()


def train(seed, lopsided=False, alpha=0.0, steps=STEPS, corners=CORNERS, snapshots=(1000,)):
    """One run. Records the held-out loss, when it first fell by 20%, when a point first changed its pair or its first
    place, and each expert's seats at the end (on the training points, which the balance loss sees)."""
    xt, yt, xh, yh = data(corners)
    U, A = start(seed, lopsided)
    L0 = held_out(U, A, xh, yh)
    _, c0, *_ = forward(U, A, xt)
    pair0, first0 = c0.sort(-1).values, c0[:, 0]
    rec = {"seed": seed, "lopsided": lopsided, "alpha": alpha, "held0": L0, "fell20": None, "pairChanged": None, "firstChanged": None,
           "seats0": seats(c0), "snapshots": {}}
    for t in range(1, steps + 1):
        U, A, _, _ = step(U, A, xt, yt, alpha)
        with torch.no_grad():
            _, c, *_ = forward(U, A, xt)
        if rec["pairChanged"] is None and not torch.equal(c.sort(-1).values, pair0):
            rec["pairChanged"] = t
        if rec["firstChanged"] is None and not torch.equal(c[:, 0], first0):
            rec["firstChanged"] = t
        if rec["fell20"] is None and held_out(U, A, xh, yh) <= 0.8 * L0:
            rec["fell20"] = t
        if t in snapshots or t == steps:
            with torch.no_grad():
                _, mse, bal, _ = loss_fn(U, A, xt, yt, alpha)
            s = seats(c)
            rec["snapshots"][t] = {"held": held_out(U, A, xh, yh), "train": float(mse), "balance": float(bal), "seats": s,
                                   "silent": sum(1 for v in s if v == 0)}
    rec["end"] = rec["snapshots"][steps]
    return rec


def predict_check(trials=2000, seed=7):
    """X5's Predict, checked: freeze both chosen experts' lines; at a point where the error falls as Red's share grows,
    one router step (any positive rate) raises Red's share. Here Red is whichever expert holds first or second place.
    Exact, not only for small steps: the two chosen scores get equal and opposite gradients, so the gap between them
    moves by -2 * rate * dL/dscore_red * |[x, 1]|^2, and Red's share is a rising function of that gap. Checked on random
    states, with the toy's own rate and with a tiny one; a state whose pair changes after the step is counted apart."""
    g = Mulberry32(seed)
    r = lambda s: (2 * g.next() - 1) * s
    out = {"trials": 0, "falling": 0, "rose": 0, "rose_tiny": 0, "pair_changed": 0}
    for _ in range(trials):
        U = torch.tensor([[r(2.0), r(2.0)] for _ in range(EXPERTS)], dtype=torch.float64)
        A = torch.tensor([[r(2.0), r(1.0)] for _ in range(EXPERTS)], dtype=torch.float64)
        x = torch.tensor([r(1.0)], dtype=torch.float64)
        y = torch.tensor([r(1.5)], dtype=torch.float64)
        _, chosen, a, lines, answer = forward(U, A, x)
        red = int(chosen[0, 0]) if g.next() < 0.5 else int(chosen[0, 1])
        j = 0 if int(chosen[0, 0]) == red else 1
        other = int(chosen[0, 1 - j])
        dL_dshare = float(2 * (answer - y) * (lines[0, red] - lines[0, other]))   # answer = s*red + (1-s)*other
        out["trials"] += 1
        if dL_dshare >= 0:
            continue
        out["falling"] += 1
        for rate, key in ((LR_ROUTER, "rose"), (1e-4, "rose_tiny")):
            U2 = U.clone().requires_grad_(True)
            l, _, _, _ = loss_fn(U2, A, x, y, 0.0)
            (gU,) = torch.autograd.grad(l, (U2,))
            U3 = (U2 - rate * gU).detach()                                     # the lines stay frozen
            _, c3, a3, _, _ = forward(U3, A, x)
            if set(c3[0].tolist()) != {red, other}:
                out["pair_changed"] += key == "rose"
                continue
            share = float(a3[0, c3[0].tolist().index(red)])
            out[key] += share > float(a[0, j])
    return out


# ---------------------------------------------------------------------------------------------------------------------
# The plain twin: toyRouter.ts in plain Python floats, the same operations in the same order (U, A: lists of 8, expert e at
# 2e and 2e + 1). Its runs are the page's bit for bit (toyRouter.parity.test.ts reads them from the fixture).

def route_plain(U, A, xs):
    """Probabilities [N][4], the chosen pair (first place first), their two weights, the mixture's answer."""
    probs, chosen, weights, answer = [], [], [], []
    for x in xs:
        g = [x * U[2 * e] + U[2 * e + 1] for e in range(EXPERTS)]
        mx = max(g)
        v = [exp_portable(gi - mx) for gi in g]
        total = 0.0
        for vi in v:
            total += vi
        p = [vi / total for vi in v]
        c0 = 0
        for e in range(1, EXPERTS):
            if p[e] > p[c0]:
                c0 = e
        c1 = 1 if c0 == 0 else 0
        for e in range(EXPERTS):
            if e != c0 and p[e] > p[c1]:
                c1 = e
        both = p[c0] + p[c1]
        a0, a1 = p[c0] / both, p[c1] / both
        probs.append(p)
        chosen.append((c0, c1))
        weights.append((a0, a1))
        answer.append(a0 * (x * A[2 * c0] + A[2 * c0 + 1]) + a1 * (x * A[2 * c1] + A[2 * c1 + 1]))
    return probs, chosen, weights, answer


def gradients_plain(U, A, xt, yt, alpha):
    """The error on the training points and its gradients, by hand (toyRouter.ts gradients)."""
    n = len(xt)
    probs, chosen, weights, answer = route_plain(U, A, xt)
    gU, gA = [0.0] * (2 * EXPERTS), [0.0] * (2 * EXPERTS)
    count = [0] * EXPERTS
    for c in chosen:
        for e in c:
            count[e] += 1
    f = [k / (2 * n) for k in count]
    mse = 0.0
    p_mean = [0.0] * EXPERTS
    for i in range(n):
        x = xt[i]
        res = answer[i] - yt[i]
        d = (2 * res) / n
        mse += res * res
        for j in range(AWAKE):
            e, a = chosen[i][j], weights[i][j]
            gA[2 * e] += d * a * x
            gA[2 * e + 1] += d * a
            line = x * A[2 * e] + A[2 * e + 1]
            gs = d * a * (line - answer[i])
            gU[2 * e] += gs * x
            gU[2 * e + 1] += gs
        fp = 0.0
        for e in range(EXPERTS):
            p_mean[e] += probs[i][e] / n
            fp += f[e] * probs[i][e]
        if alpha:
            for m in range(EXPERTS):
                gs = alpha * (EXPERTS / n) * probs[i][m] * (f[m] - fp)
                gU[2 * m] += gs * x
                gU[2 * m + 1] += gs
    balance = 0.0
    for e in range(EXPERTS):
        balance += f[e] * p_mean[e]
    return gU, gA, mse / n, EXPERTS * balance, f


def step_plain(U, A, xt, yt, alpha, freeze_lines=False):
    """One step of plain gradient descent, in place (toyRouter.ts step)."""
    gU, gA, *_ = gradients_plain(U, A, xt, yt, alpha)
    for i in range(2 * EXPERTS):
        U[i] -= LR_ROUTER * gU[i]
        if not freeze_lines:
            A[i] -= LR_LINES * gA[i]


def held_out_plain(U, A, xh, yh):
    answer = route_plain(U, A, xh)[3]
    m = 0.0
    for i in range(len(xh)):
        d = answer[i] - yh[i]
        m += d * d
    return m / len(xh)


def run_plain(seed, lopsided=False, alpha=0.0, steps=STEPS, corners=CORNERS, at=()):
    """One run of the page's engine in plain floats: the state (U, A, held-out error) at each step in `at` and at the end."""
    xt, yt, xh, yh = (v.tolist() for v in data(corners))
    U, A = (v.flatten().tolist() for v in start(seed, lopsided))
    out = {}
    for t in range(1, steps + 1):
        step_plain(U, A, xt, yt, alpha)
        if t in at or t == steps:
            out[t] = {"U": list(U), "A": list(A), "held": held_out_plain(U, A, xh, yh)}
    return out


def commit():
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        c = subprocess.run(["git", "-C", here, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", here, "status", "--porcelain", "--", "toy_router.py"], capture_output=True, text=True).stdout.strip()
        return c + ("+dirty" if dirty else "")
    except Exception:
        return "unknown"


def fixture(path, seeds=(1, 2, 3, 7, 13), checkpoints=(1, 200)):
    """Parameters after step 1 and 200 for a few seeds in every arm, plus the data, for toyRouter.parity.test.ts."""
    xt, yt, xh, yh = data()
    arms = {"even": (False, 0.0), "lopsided": (True, 0.0), "lopsided+balance": (True, ALPHA), "even+balance": (False, ALPHA)}
    out = {"constants": {"experts": EXPERTS, "awake": AWAKE, "corners": CORNERS, "nTrain": N_TRAIN, "nHeld": N_HELD, "dataSeed": DATA_SEED,
                         "lrLines": LR_LINES, "lrRouter": LR_ROUTER, "initRouter": INIT_ROUTER, "initLines": INIT_LINES,
                         "tilt": TILT, "tilted": list(TILTED), "alpha": ALPHA},
           "xt": xt.tolist(), "yt": yt.tolist(), "runs": [], "plain": []}
    # exp_portable on inputs the toy meets (score gaps, 0 down to about -20) and well beyond, for the test to hold to
    # Node's Math.exp and toyRouter.ts's portableExp, bit for bit
    g = Mulberry32(99)
    xs = [0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 709.78, -745.13, 1e-300, -1e-300, 3.7e-9, -3.7e-9, 0.34657359, 1.0397205]
    xs += [-20 * g.next() for _ in range(1500)] + [(2 * g.next() - 1) * 50 for _ in range(400)] + [(2 * g.next() - 1) * 700 for _ in range(100)]   # finite (JSON has no Infinity)
    out["exp"] = {"x": xs, "y": [exp_portable(v) for v in xs]}
    for arm, (lop, alpha) in arms.items():
        for seed in seeds:
            U, A = start(seed, lop)
            run = {"arm": arm, "seed": seed, "U0": U.flatten().tolist(), "A0": A.flatten().tolist(), "at": {}}
            for t in range(1, max(checkpoints) + 1):
                U, A, _, _ = step(U, A, xt, yt, alpha)
                if t in checkpoints:
                    run["at"][t] = {"U": U.flatten().tolist(), "A": A.flatten().tolist(), "held": held_out(U, A, xh, yh)}
            with torch.no_grad():
                p, c, a, _, ans = forward(*start(seed, lop), xt)
            run["forward0"] = {"probs": p.flatten().tolist(), "chosen": c.flatten().tolist(), "weights": a.flatten().tolist(),
                               "answer": ans.tolist()}
            out["runs"].append(run)
            out["plain"].append({"arm": arm, "seed": seed, "at": run_plain(seed, lop, alpha, STEPS, at=(1, 200))})
    with open(path, "w") as f:
        json.dump(out, f)
        f.write("\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=None, help="the record (JSON); default: print only")
    ap.add_argument("--fixture", default=None, help="write the parity fixture for toyRouter.parity.test.ts")
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--gentle", action="store_true", help="also run the gentle curve (slopes 0.5, 1, 1.5, 2)")
    ap.add_argument("--more", type=int, default=0, help="also run this many further seeds (21 on) for the rates")
    a = ap.parse_args(argv)
    torch.set_num_threads(1)
    if a.fixture:
        fixture(a.fixture)
        print(f"fixture: {a.fixture}")
    arms = {"even": (False, 0.0), "lopsided": (True, 0.0), "lopsided+balance": (True, ALPHA), "even+balance": (False, ALPHA)}
    record = {"commit": commit(), "torch": torch.__version__, "python": sys.version.split()[0], "when": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "card": "CPU (no GPU)", "steps": a.steps, "seeds": SEEDS,
              "setup": {"corners": CORNERS, "nTrain": N_TRAIN, "nHeld": N_HELD, "dataSeed": DATA_SEED, "lrLines": LR_LINES, "lrRouter": LR_ROUTER,
                        "initRouter": INIT_ROUTER, "initLines": INIT_LINES, "tilt": TILT, "tilted": list(TILTED), "alpha": ALPHA},
              "curves": {}}
    curves = {"bent": CORNERS, **({"gentle": GENTLE} if a.gentle else {})}
    for cname, corners in curves.items():
        res = {}
        for arm, (lop, alpha) in arms.items():
            runs = [train(s, lop, alpha, a.steps, corners) for s in SEEDS + list(range(21, 21 + a.more))]
            res[arm] = runs
            gate = [r for r in runs[:20]]
            silent = [r["end"]["silent"] for r in runs[:20]]
            held = sorted(r["end"]["held"] for r in runs[:20])
            print(f"{cname:6s} {arm:17s} held {held[9]:.4f}..{held[10]:.4f} (median pair) worst {held[-1]:.4f}  silent at the end "
                  f"{[silent.count(k) for k in range(4)]} (0,1,2,3 experts)  fell 20% by step {max((r['fell20'] or 10**9) for r in gate)}  "
                  f"pair changed by step {max((r['pairChanged'] or 10**9) for r in gate)}", flush=True)
        record["curves"][cname] = res
    record["predict"] = predict_check()
    print("predict:", record["predict"])
    if a.out:
        with open(a.out, "w") as f:
            json.dump(record, f, indent=1)
            f.write("\n")
        print(f"record: {a.out}")


if __name__ == "__main__":
    main()
