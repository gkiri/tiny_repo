"""expert.py - the action expert: a small transformer that reads the trunk at every layer, as in pi0 (SPEC §6).

Its tokens (openpi's "suffix", 9 in all): 1 robot state token and 8 action tokens, one per command slot. Six
blocks of width 128, one per trunk block. At layer l the expert makes its own queries, keys and values, projected
to the trunk's 6 heads of 32 (8 in the base size), and its keys and values are **joined to the trunk's keys and
values of the same layer**. So an action token at layer 4 reads what the trunk knew at layer 4: the picture and the
words at the same depth, not only the trunk's final answer. That is pi0's arrangement (each token routed to its own
weights, the two sets meeting only inside attention), and it is what a learner will find in openpi's gemma.py.

Who reads whom (openpi's three blocks, model.make_attn_mask):
  - the trunk's 162 tokens read each other only (so the trunk never sees an action);
  - the expert's state token reads the trunk and itself;
  - each action token reads the trunk, the state and every action token (in parallel, no left-to-right order).

Time enters by adaptive layer norm (openpi's pi0.5 adaRMS, Tiny Flow Matching's adaLN-zero): from the time t one
small MLP makes a vector, and from it each block makes a scale, a shift and a gate for each of its two norms. The
gates start at zero, so a new block starts as the identity. Only the flow head uses t; the other heads pass t = 0
and zero action inputs (heads.py), so their adaptive norms become fixed learned ones.

Two ways to run the same numbers:
  - ActionExpert.forward(cache, state, x, t): the trunk has already run and its keys and values are cached. This is
    how planning works (the trunk once, the expert K times) and how training runs (cheaper, same result).
  - joint_forward(trunk, expert, ...): openpi's compute_loss way, both token sets in one attention per layer with the
    block mask. It exists so the tests can prove the two agree, and that the trunk's output ignores the actions.

Choices the spec left open, recorded here: the expert's state token is the same three numbers as the trunk's state
token, through its own linear layer (openpi's state_proj); action slots get learned position vectors (without them
the 8 zero inputs of the regression heads would be 8 identical tokens); the time MLP is openpi pi0.5's
(time_mlp_in, swish, time_mlp_out, swish).
"""
from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F

from .model import MLP, RMSNorm, VLAConfig, attend, make_attn_mask, merge_heads, posemb_sincos, split_heads

# openpi's mask_ar for the expert's tokens: the state starts a block, the first action starts the next one
SUFFIX_AR = [1, 1, 0, 0, 0, 0, 0, 0, 0]


def adaptive_norm(norm, modulation):
    """RMS-normalise, then scale and shift by the time: x * (1 + scale) + shift. Returns it and the gate."""
    scale, shift, gate = modulation.chunk(3, dim=-1)
    return lambda x: norm(x) * (1 + scale[:, None]) + shift[:, None], gate[:, None]


class ExpertBlock(nn.Module):
    """One expert block. Like TrunkBlock it has two halves, qkv and finish, so its attention can be joined.

    The queries, keys and values go from width 128 to the trunk's 6 heads of 32 (192), and the attention output
    comes back from 192 to 128 (in the base size: 8 heads, 256). That is what lets the two sets of keys sit side by
    side in one softmax.
    """

    def __init__(self, width, heads, head_width, mlp_ratio):
        super().__init__()
        self.heads = heads
        self.pre_attention_norm = RMSNorm(width, learnable=False)
        self.qkv_proj = nn.Linear(width, 3 * heads * head_width)
        self.attn_out = nn.Linear(heads * head_width, width)
        self.pre_ffw_norm = RMSNorm(width, learnable=False)
        self.mlp = MLP(width, mlp_ratio)
        self.modulation = nn.Linear(width, 6 * width)  # (scale, shift, gate) for each of the two norms
        nn.init.zeros_(self.modulation.weight)  # adaLN-zero: every gate starts shut, so the block starts as identity
        nn.init.zeros_(self.modulation.bias)

    def qkv(self, x, cond):
        attention_mod, _ = self.modulation(cond).chunk(2, dim=-1)
        norm, _ = adaptive_norm(self.pre_attention_norm, attention_mod)
        q, k, v = self.qkv_proj(norm(x)).chunk(3, dim=-1)
        return split_heads(q, self.heads), split_heads(k, self.heads), split_heads(v, self.heads)

    def finish(self, x, mixed, cond):
        attention_mod, ffw_mod = self.modulation(cond).chunk(2, dim=-1)
        _, gate1 = adaptive_norm(self.pre_attention_norm, attention_mod)
        x = x + gate1 * self.attn_out(merge_heads(mixed))
        norm, gate2 = adaptive_norm(self.pre_ffw_norm, ffw_mod)
        return x + gate2 * self.mlp(norm(x))


@dataclass
class Cache:
    """The trunk's keys and values per layer and its padding mask: all the expert needs from the trunk."""
    keys: list
    values: list
    prefix_mask: torch.Tensor

    @classmethod
    def from_trunk(cls, out, detach=False):
        if detach:  # the trunk is frozen (training stage 2): no gradient flows back into it
            return cls([k.detach() for k in out.keys], [v.detach() for v in out.values], out.prefix_mask)
        return cls(out.keys, out.values, out.prefix_mask)

    def first(self, n):
        """The first n scenes only (a batch of demonstration frames followed by pointing scenes)."""
        return Cache([k[:n] for k in self.keys], [v[:n] for v in self.values], self.prefix_mask[:n])

    def expand(self, repeats):
        """Repeat every scene `repeats` times (several samples per scene share one trunk pass)."""
        rep = lambda x: x.repeat_interleave(repeats, dim=0)
        return Cache([rep(k) for k in self.keys], [rep(v) for v in self.values], rep(self.prefix_mask))


class ActionExpert(nn.Module):
    """(cache, state, x, t) -> one hidden vector per action slot, [B, 8, 128]. The heads add the last layer."""

    def __init__(self, config=None):
        super().__init__()
        cfg = self.config = config or VLAConfig()
        d = cfg.expert_width
        self.state_proj = nn.Linear(cfg.state_dim, d)
        self.action_in_proj = nn.Linear(cfg.action_dim, d)
        self.action_position = nn.Parameter(torch.randn(cfg.horizon, d) * 0.02)
        self.time_mlp_in = nn.Linear(d, d)
        self.time_mlp_out = nn.Linear(d, d)
        self.blocks = nn.ModuleList(ExpertBlock(d, cfg.heads, cfg.head_width, cfg.expert_mlp_ratio)
                                    for _ in range(cfg.depth))
        self.final_norm = RMSNorm(d, learnable=False)
        self.final_modulation = nn.Linear(d, 2 * d)  # scale and shift before the heads' last layer
        nn.init.zeros_(self.final_modulation.weight)
        nn.init.zeros_(self.final_modulation.bias)

    def embed_suffix(self, state, x, t):
        """The 9 expert tokens [B, 9, 128] and the time vector cond [B, 128] that every block reads."""
        state_x = self.state_proj(state.float())[:, None]
        actions_x = self.action_in_proj(x.float()) + self.action_position
        cond = F.silu(self.time_mlp_out(F.silu(self.time_mlp_in(posemb_sincos(t, self.config.expert_width)))))
        return torch.cat([state_x, actions_x], dim=1), cond

    def suffix_mask(self, prefix_mask):
        """bool [B, 9, 162 + 9]: the expert's rows of the full block mask (its queries; every key)."""
        suffix_valid = torch.ones(prefix_mask.shape[0], len(SUFFIX_AR), dtype=torch.bool, device=prefix_mask.device)
        full = make_attn_mask(torch.cat([prefix_mask, suffix_valid], dim=1),
                              [0] * prefix_mask.shape[1] + SUFFIX_AR)
        return full[:, prefix_mask.shape[1]:]

    def head_input(self, s, cond):
        """The action tokens after the last adaptive norm: [B, 8, 128]."""
        scale, shift = self.final_modulation(cond).chunk(2, dim=-1)
        s = self.final_norm(s) * (1 + scale[:, None]) + shift[:, None]
        return s[:, 1:]

    def forward(self, cache, state, x, t):
        """cache: the trunk's keys and values; state [B, 3]; x [B, 8, 3] (noisy actions, or zeros); t [B]."""
        s, cond = self.embed_suffix(state, x, t)
        mask = self.suffix_mask(cache.prefix_mask)
        for block, trunk_k, trunk_v in zip(self.blocks, cache.keys, cache.values):
            q, k, v = block.qkv(s, cond)
            k = torch.cat([trunk_k, k], dim=2)  # join the trunk's keys of the same layer...
            v = torch.cat([trunk_v, v], dim=2)  # ...and its values
            s = block.finish(s, attend(q, k, v, mask), cond)
        return self.head_input(s, cond)


def joint_forward(trunk, expert, image, words, state, x, t):
    """openpi's compute_loss path: trunk and expert in one attention per layer, with the full block mask.

    Returns (the trunk's last hidden [B, 162, 192], the expert's head input [B, 8, 128]). The block mask stops the
    trunk's queries from reading the expert's keys, so the first output must not depend on x or t at all, and the
    second must equal ActionExpert.forward on the cached trunk. tests/test_model_expert.py checks both.
    """
    p, valid = trunk.embed_prefix(image, words, state)
    s, cond = expert.embed_suffix(state, x, t)
    n_prefix = p.shape[1]
    suffix_valid = torch.ones(s.shape[:2], dtype=torch.bool, device=s.device)
    mask = make_attn_mask(torch.cat([valid, suffix_valid], dim=1), [0] * n_prefix + SUFFIX_AR)
    for index, (tb, eb) in enumerate(zip(trunk.blocks, expert.blocks)):
        qp, kp, vp = tb.qkv(p)
        qs, ks, vs = eb.qkv(s, cond)
        mixed = attend(torch.cat([qp, qs], dim=2), torch.cat([kp, ks], dim=2), torch.cat([vp, vs], dim=2), mask)
        p = tb.finish(p, mixed[:, :, :n_prefix])
        s = eb.finish(s, mixed[:, :, n_prefix:], cond)
        p, _ = trunk.after_block(index, p)
    return p, expert.head_input(s, cond)
