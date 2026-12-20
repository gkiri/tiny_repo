"""Faster mixture layers for training on T4 cards. Same parameters, same sums as model.py.

model.py loops over the 8 experts and, for each, finds the tokens that chose it (torch.where) and
gathers them. That is easy to read and slow on a GPU. Two other ways to do the same arithmetic:

  sorted   sort the 2N seats by expert once, so each expert's tokens sit in one contiguous slice;
           run the 8 experts on their slices and add every result back with one index_add_.
  padded   lay the seats out as [experts, C, d] with C = the busiest expert's count (rounded up),
           stack the 8 experts' weights and do the whole layer as three batched matmuls.

Both keep model.py's parameters (no converter: a checkpoint loads in either), its router (float32,
ties to the lower expert), its balance loss and both hooks (experts sent home, a fixed table).
test_fast.py holds them to model.py's outputs and gradients. `use(model, design)` switches a model
between "loop" (model.py itself), "sorted" and "padded" in place.
"""
import torch
import torch.nn.functional as F

from model import MixtureLayer, balance_loss, wide

DESIGNS = ("loop", "sorted", "padded")
PAD_TO = 64  # the padded design rounds C up to a multiple of this: fewer distinct shapes, tensor-core friendly


def _seats(chosen):
    """Every (token, seat) pair sorted by expert. A stable sort keeps tokens in order inside an expert."""
    k = chosen.shape[-1]
    expert_of_seat = chosen.reshape(-1)
    order = torch.argsort(expert_of_seat, stable=True)
    return order, order // k, expert_of_seat[order]


class FastMixture(MixtureLayer):
    design = "sorted"

    def forward(self, x, ids=None, real=None):
        B, T, d = x.shape
        probs, chosen, weights = self.route(x, ids)
        mix = weights
        if self.removed:  # an expert sent home adds nothing; the other one keeps its weight
            keep = torch.ones(len(self.experts), device=x.device, dtype=weights.dtype)
            keep[list(self.removed)] = 0
            mix = weights * keep[chosen]
        flat = x.reshape(-1, d)
        out = self._padded(flat, chosen, mix) if self.design == "padded" else self._sorted(flat, chosen, mix)
        if real is None:
            real = torch.ones(B * T, dtype=torch.bool, device=x.device)
        balance, f = balance_loss(probs, chosen, real)
        routing = {"chosen": chosen.view(B, T, -1), "weights": weights.view(B, T, -1),
                   "probs": probs.view(B, T, -1), "balance": balance, "f": f}
        return out.view(B, T, d), routing

    def _sorted(self, flat, chosen, weights):
        order, token, expert = _seats(chosen)
        counts = torch.bincount(expert, minlength=len(self.experts)).tolist()  # one wait for the GPU per layer
        xs = flat.index_select(0, token)
        parts = [self.experts[e](part) for e, part in enumerate(xs.split(counts)) if counts[e]]
        y = torch.cat(parts) * weights.reshape(-1)[order, None]
        out = torch.zeros_like(wide(flat))
        return out.index_add_(0, token, y.to(out.dtype))

    def _padded(self, flat, chosen, weights):
        order, token, expert = _seats(chosen)
        n_experts, d = len(self.experts), flat.shape[-1]
        counts = torch.bincount(expert, minlength=n_experts)
        C = -(-int(counts.max()) // PAD_TO) * PAD_TO                   # one wait for the GPU per layer
        starts = torch.cumsum(counts, 0) - counts
        slot = torch.arange(expert.numel(), device=flat.device) - starts[expert]
        buf = flat.new_zeros(n_experts, C, d)
        buf[expert, slot] = flat[token]
        gate_up = torch.stack([torch.cat([e.w1.weight, e.w3.weight]) for e in self.experts])  # [E, 2h, d]
        down = torch.stack([e.w2.weight for e in self.experts])                               # [E, d, h]
        gate, up = torch.bmm(buf, gate_up.transpose(1, 2)).chunk(2, dim=-1)
        yb = torch.bmm(F.silu(gate) * up, down.transpose(1, 2))                              # [E, C, d]
        y = yb[expert, slot] * weights.reshape(-1)[order, None]
        out = torch.zeros_like(wide(flat))
        return out.index_add_(0, token, y.to(out.dtype))


def use(model, design):
    """Switch every mixture layer of `model` to a design, in place. Parameters are untouched."""
    assert design in DESIGNS, design
    for layer in model.mixture_layers():
        if design == "loop":
            layer.__class__ = MixtureLayer
        else:
            layer.__class__ = FastMixture
            layer.design = design
    return model


def speed_up(model, design="sorted", compile=False):
    """The model as training runs it: a design for the mixture, and torch.compile if asked.

    Returns (module to call, a note of what was used). Dense models compile whole. A mixture's graph
    breaks at its data-dependent step (counting each expert's tokens); after the first new count
    torch.compile marks those sizes dynamic instead of recompiling for every step.
    """
    use(model, design)
    note = {"design": design if model.mixture_layers() else "dense", "compile": bool(compile)}
    if compile:
        return torch.compile(model), note
    return model, note
