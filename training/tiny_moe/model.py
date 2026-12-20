"""Troupe: a tiny mixture of experts, written to be read.

Three models share everything except the feed-forward part of each block:

    troupe        8 experts of hidden 512, a router chooses 2 for every token
    dense_awake   one gated block of hidden 1,024  (the same work per token as troupe)
    dense_stored  one gated block of hidden 4,096  (the same stored size as troupe)

The shape follows Mixtral, so Hugging Face's MixtralForCausalLM can check us (parity_hf.py).
This file is the readable version: the mixture is a plain loop over experts. fast.py does the
same sums faster, and test_fast.py holds the two to the same outputs and gradients.
"""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

PAD, SCENE, DRAW, TUNE, END = 0, 1, 2, 3, 4  # the special ids (SPEC section 2)


@dataclass(frozen=True)
class Config:
    name: str
    feed_forward: str        # "mixture" or "dense"
    hidden: int              # each expert's hidden size, or the dense block's
    vocab: int = 4096
    d: int = 256             # width of the residual stream
    layers: int = 6
    heads: int = 8
    window: int = 512        # longest row, and longest thing the model can write
    experts: int = 8
    awake: int = 2           # experts chosen per token
    theta: float = 10000.0   # rotary base
    eps: float = 1e-5        # RMSNorm
    std: float = 0.02        # init


CONFIGS = {
    "troupe": Config("troupe", "mixture", 512),
    "dense_awake": Config("dense_awake", "dense", 1024),
    "dense_stored": Config("dense_stored", "dense", 4096),
}


def wide(x):
    """At least float32: fp16 is fine for big matrix products, not for norms, softmaxes or sums."""
    return x.to(torch.promote_types(x.dtype, torch.float32))


class RMSNorm(nn.Module):
    """Scale each vector to unit root-mean-square, then by a learned gain. Always in float32."""

    def __init__(self, d, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        x = wide(x)
        return self.weight * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps))


def rotary_tables(head_dim, window, theta):
    """cos and sin for every position, laid out as Hugging Face does (two halves, not interleaved)."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    angles = torch.arange(window, dtype=torch.float32)[:, None] * inv_freq[None, :]
    angles = torch.cat([angles, angles], dim=-1)               # [window, head_dim]
    return angles.cos(), angles.sin()


def rotate_half(x):
    half = x.shape[-1] // 2
    return torch.cat([-x[..., half:], x[..., :half]], dim=-1)


def apply_rotary(x, cos, sin):
    # Turning q and k by an angle that grows with position makes q . k depend only on the distance
    # between two tokens, so a document scores the same wherever it sits in a packed row.
    return x * cos + rotate_half(x) * sin


class Attention(nn.Module):
    """Causal self-attention that stays inside one document of a packed row."""

    def __init__(self, cfg):
        super().__init__()
        self.heads, self.head_dim = cfg.heads, cfg.d // cfg.heads
        self.q = nn.Linear(cfg.d, cfg.d, bias=False)
        self.k = nn.Linear(cfg.d, cfg.d, bias=False)
        self.v = nn.Linear(cfg.d, cfg.d, bias=False)
        self.o = nn.Linear(cfg.d, cfg.d, bias=False)
        cos, sin = rotary_tables(self.head_dim, cfg.window, cfg.theta)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def forward(self, x, mask=None, cache=None):
        """mask [B, 1, T, T]: True where position i may look at position j (see document_mask)."""
        B, T, _ = x.shape
        split = lambda t: t.view(B, T, self.heads, self.head_dim).transpose(1, 2)  # [B, heads, T, head_dim]
        q, k, v = split(self.q(x)), split(self.k(x)), split(self.v(x))

        start = cache["k"].shape[2] if cache and "k" in cache else 0   # tokens already in the cache
        cos = self.cos[start:start + T].to(q.dtype)
        sin = self.sin[start:start + T].to(q.dtype)
        q, k = apply_rotary(q, cos, sin), apply_rotary(k, cos, sin)

        if cache is not None:                                     # writing: keep every key and value seen
            if "k" in cache:
                k, v = torch.cat([cache["k"], k], dim=2), torch.cat([cache["v"], v], dim=2)
            cache["k"], cache["v"] = k, v

        if mask is not None:                                      # a packed row: stay inside each document
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        elif T == 1:                                              # one new token sees everything before it
            y = F.scaled_dot_product_attention(q, k, v)
        elif start == 0:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:                                                     # several new tokens after a cache
            seen = torch.arange(start + T, device=x.device)[None, :] <= (start + torch.arange(T, device=x.device))[:, None]
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=seen)
        return self.o(y.transpose(1, 2).reshape(B, T, -1))


def document_mask(doc):
    """Who may look at whom in a packed row: position i sees position j when j is not in its future
    and both belong to the same document. Padding (doc 0) only sees padding, so no row is empty."""
    T = doc.shape[1]
    causal = torch.ones(T, T, dtype=torch.bool, device=doc.device).tril()
    return (causal & (doc[:, :, None] == doc[:, None, :]))[:, None]    # [B, 1, T, T]


class Expert(nn.Module):
    """A gated feed-forward block (SwiGLU): w2( silu(w1 x) * w3 x ). Hugging Face's w1, w2, w3."""

    def __init__(self, d, hidden):
        super().__init__()
        self.w1 = nn.Linear(d, hidden, bias=False)   # the gate
        self.w3 = nn.Linear(d, hidden, bias=False)   # the value it lets through
        self.w2 = nn.Linear(hidden, d, bias=False)   # back to the residual stream

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class DenseLayer(Expert):
    """The ordinary feed-forward block: one expert that every token uses. No routing to report."""

    def forward(self, x, ids=None, real=None):
        return super().forward(x), None


def choose(probs, k):
    """The k largest probabilities; on a tie the lower expert number wins (a stable sort keeps order)."""
    top_p, top_i = torch.sort(probs, dim=-1, descending=True, stable=True)
    return top_p[..., :k], top_i[..., :k]


def balance_loss(probs, chosen, real):
    """8 * sum_i f_i * p_i over real tokens. f_i = expert i's share of all seats, p_i = its mean probability.

    It is 1 when the work is even (every f_i = p_i = 1/8) and grows as it piles onto a few experts.
    Only p carries a gradient: the router is nudged to spread probability where seats pile up.
    """
    n_experts = probs.shape[-1]
    m = real.reshape(-1, 1).to(probs.dtype)                       # 1 for a real token, 0 for padding
    n = m.sum().clamp(min=1)
    seats = F.one_hot(chosen.reshape(-1, chosen.shape[-1]), n_experts).sum(1).to(probs.dtype)  # [N, E]
    f = (seats * m).sum(0) / (n * chosen.shape[-1])               # sums to 1: a token fills k seats
    p = (probs.reshape(-1, n_experts) * m).sum(0) / n
    return n_experts * (f * p).sum(), f


class MixtureLayer(nn.Module):
    """A router and 8 experts. Each token goes to the 2 experts the router likes most.

    Two hooks for later modules:
      removed  -- experts sent home: they add nothing, and the other chosen expert keeps its weight
      table    -- a fixed [vocab, experts] table of probabilities that replaces the router
    """

    def __init__(self, cfg):
        super().__init__()
        self.awake = cfg.awake
        self.router = nn.Linear(cfg.d, cfg.experts, bias=False)
        self.experts = nn.ModuleList(Expert(cfg.d, cfg.hidden) for _ in range(cfg.experts))
        self.removed = set()
        self.table = None

    def route(self, x, ids=None):
        """Scores, probabilities, the chosen experts and their weights. Float32 even under fp16."""
        with torch.autocast(device_type=x.device.type, enabled=False):
            if self.table is not None:                            # a fixed table looks up the token id
                probs = self.table.to(x.device, wide(x).dtype)[ids.reshape(-1)]
            else:
                probs = F.softmax(self.router(wide(x.reshape(-1, x.shape[-1]))), dim=-1)
            top_p, chosen = choose(probs, self.awake)
            weights = top_p / top_p.sum(-1, keepdim=True)         # the two weights add to 1
        return probs, chosen, weights

    def forward(self, x, ids=None, real=None):
        B, T, d = x.shape
        probs, chosen, weights = self.route(x, ids)
        flat = x.reshape(-1, d)
        out = torch.zeros_like(wide(flat))
        for e, expert in enumerate(self.experts):
            token, seat = torch.where(chosen == e)                # who chose expert e, and as first or second
            if token.numel() == 0 or e in self.removed:
                continue
            y = expert(flat[token]) * weights[token, seat, None]
            out.index_add_(0, token, y.to(out.dtype))             # each token gets its two parts added back
        if real is None:
            real = torch.ones(B * T, dtype=torch.bool, device=x.device)
        balance, f = balance_loss(probs, chosen, real)
        routing = {"chosen": chosen.view(B, T, -1), "weights": weights.view(B, T, -1),
                   "probs": probs.view(B, T, -1), "balance": balance, "f": f}
        return out.view(B, T, d), routing


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d, cfg.eps)
        self.attn = Attention(cfg)
        self.ff_norm = RMSNorm(cfg.d, cfg.eps)
        self.ff = MixtureLayer(cfg) if cfg.feed_forward == "mixture" else DenseLayer(cfg.d, cfg.hidden)

    def forward(self, h, ids=None, mask=None, real=None, cache=None):
        h = h + self.attn(self.attn_norm(h), mask, cache)
        y, routing = self.ff(self.ff_norm(h), ids, real)
        return h + y, routing


class Troupe(nn.Module):
    """Embedding, 6 blocks, a final norm, and the embedding again (tied) to score the next token."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab, cfg.d)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.layers))
        self.norm = RMSNorm(cfg.d, cfg.eps)
        self.reset_parameters()

    def reset_parameters(self):
        # normal(0.02) everywhere; the two matrices that write into h (o and w2) smaller, so the
        # residual stream does not grow with depth: 0.02 / sqrt(2 * layers) = 0.02 / sqrt(12).
        small = self.cfg.std / math.sqrt(2 * self.cfg.layers)
        for name, p in self.named_parameters():
            if p.dim() == 1:
                nn.init.ones_(p)
            elif name.endswith(("attn.o.weight", "w2.weight")):
                nn.init.normal_(p, 0.0, small)
            else:
                nn.init.normal_(p, 0.0, self.cfg.std)

    def mixture_layers(self):
        return [b.ff for b in self.blocks if isinstance(b.ff, MixtureLayer)]

    def send_home(self, layer, expert):
        """Switch one expert off in one layer. Tokens that chose it keep the other expert's weight."""
        self.blocks[layer].ff.removed.add(expert)

    def set_table(self, layer, table):
        """Replace one layer's router by a fixed [vocab, experts] probability table (None restores it)."""
        self.blocks[layer].ff.table = table

    def new_cache(self):
        return [{} for _ in self.blocks]

    def forward(self, ids, doc=None, routing=False, cache=None):
        """ids [B, T]; doc [B, T] (document number in the row, 0 = padding) or None for one document.

        Returns logits [B, T, vocab], the balance loss per layer [layers] (zeros for a dense model),
        and, if routing=True, one dict per layer with the chosen experts, their weights and all 8
        probabilities. The experts that process token t help predict token t + 1.
        """
        real = (doc != 0).reshape(-1) if doc is not None else None
        mask = document_mask(doc) if doc is not None else None
        h = self.embed(ids)
        balances, routes = [], []
        for i, block in enumerate(self.blocks):
            h, r = block(h, ids, mask, real, cache[i] if cache is not None else None)
            balances.append(r["balance"] if r is not None else h.new_zeros(()))
            routes.append(r)
        logits = self.norm(h) @ self.embed.weight.t()
        return logits, torch.stack(balances).float(), (routes if routing else None)


def build(name, **overrides):
    """A model by name, optionally shrunk for tests: build("troupe", d=32, layers=2)."""
    from dataclasses import replace
    return Troupe(replace(CONFIGS[name], **overrides))


def targets(tokens, doc):
    """Position t has a target when the next position is in the same, real document (SPEC 3)."""
    has = (doc[:, 1:] == doc[:, :-1]) & (doc[:, :-1] != 0)
    return tokens[:, 1:], has


def token_losses(logits, tokens, doc):
    """Cross-entropy at every position that has a target: (losses [B, T-1], mask [B, T-1])."""
    nxt, has = targets(tokens, doc)
    losses = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.shape[-1]), nxt.reshape(-1).long(),
                             reduction="none").view_as(nxt).float()
    return losses * has, has


def lm_loss(logits, tokens, doc):
    losses, has = token_losses(logits, tokens, doc)
    return losses.sum() / has.sum().clamp(min=1)


def count_params(model):
    """(stored, awake per token). Awake counts the table once, the router, norms, attention and 2 experts."""
    stored = sum(p.numel() for p in model.parameters())
    asleep = 0
    for layer in model.mixture_layers():
        per_expert = sum(p.numel() for p in layer.experts[0].parameters())
        asleep += (len(layer.experts) - layer.awake) * per_expert
    return stored, stored - asleep


def from_checkpoint(path, device="cpu"):
    """Rebuild a model from any file train.py writes (ckpt.pt or final.pt): it stores the config."""
    state = torch.load(path, map_location="cpu", weights_only=False)
    model = Troupe(Config(**state["config"]))
    model.load_state_dict(state["model"])
    return model.to(device)
