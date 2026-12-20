"""Granite 3.1 1B-A400M base: a real mixture of experts, written to be read like model.py (Troupe).

    from granite import load
    model = load("/path/to/snapshot")              # config.json + model-0000x-of-00002.safetensors
    logits, routes = model(ids)                    # routes[layer] = chosen experts, their weights, all 32 scores

Where every fact comes from (two sources, nothing from memory):
  CONFIG  config.json of ibm-granite/granite-3.1-1b-a400m-base at REVISION; a copy sits beside this file.
  HF      transformers v5.20.0, src/transformers/models/granitemoe/modeling_granitemoe.py (sha256 in HF_FILE_SHA256).
          "HF 129" means line 129 of that file.

What is the same as Troupe: RMSNorm, rotary positions, causal attention, gated (SwiGLU) experts, a router with
no bias that picks the experts with the largest scores, weights that add to 1, a table tied to the output.
What is different, and why the course has to say so:
  * 32 experts of hidden 512 in every layer, 8 awake for each token (CONFIG 14, 19, 22).
  * four multipliers (CONFIG 7, 9, 15, 25): the embedding is multiplied by 12, every attention and expert output by
    0.22 before it is added back, attention scores by 1/64 (not 1/sqrt(64) = 1/8), and the logits are divided by 6.
  * attention shares each key-value head between two query heads (16 query heads, 8 key-value heads: CONFIG 18, 21).
  * the router keeps the 8 largest raw scores and takes a softmax over those 8 only (HF 129-131). That gives
    exactly Troupe's weights: softmax over all, keep the top, divide by their sum (the shared denominator cancels).
The experts that process token t help predict token t + 1, as in Troupe. The route at t never depends on later tokens.
"""
import json
import math
from dataclasses import dataclass, fields
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = "ibm-granite/granite-3.1-1b-a400m-base"
REVISION = "408b6e90baab8cf24f4aa9f8e19703ffa0a53b29"     # the hub commit of 2025-01-31; weights are bfloat16
TRANSFORMERS = "5.20.0"
HF_FILE = "src/transformers/models/granitemoe/modeling_granitemoe.py"
HF_FILE_SHA256 = "493ad75906ef3b72deaa614cd887f0546bd9338abd1883197744634c4cd40ef3"
HERE = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Config:
    vocab: int = 49152                 # CONFIG 34 "vocab_size"
    d: int = 1024                      # CONFIG 12 "hidden_size": width of the residual stream
    layers: int = 24                   # CONFIG 20 "num_hidden_layers"
    heads: int = 16                    # CONFIG 18 "num_attention_heads"
    kv_heads: int = 8                  # CONFIG 21 "num_key_value_heads"
    experts: int = 32                  # CONFIG 22 "num_local_experts"
    awake: int = 8                     # CONFIG 19 "num_experts_per_tok"
    hidden: int = 512                  # CONFIG 14 "intermediate_size": each expert's hidden size
    eps: float = 1e-6                  # CONFIG 26 "rms_norm_eps"
    theta: float = 1500000.0           # CONFIG 28 "rope_theta"
    embedding_multiplier: float = 12.0     # CONFIG 9;  used at HF 446
    residual_multiplier: float = 0.22      # CONFIG 25; used at HF 357 and 361
    attention_multiplier: float = 0.015625 # CONFIG 7;  HF 272: it replaces 1/sqrt(head_dim)
    logits_scaling: float = 6.0            # CONFIG 15; HF 609: logits are divided by it

    @property
    def head_dim(self):                # HF 270: hidden_size // num_attention_heads = 64
        return self.d // self.heads

    @classmethod
    def from_json(cls, path=HERE / "config.json"):
        c = json.loads(Path(path).read_text())
        assert c["model_type"] == "granitemoe" and c["hidden_act"] == "silu" and not c["attention_bias"]
        assert c["tie_word_embeddings"], "the output table is the embedding table (CONFIG 30)"
        theta = c.get("rope_theta") or c["rope_parameters"]["rope_theta"]   # 4.x files say rope_theta
        assert not c.get("rope_scaling"), "plain rotary positions only (CONFIG 27: null)"
        return cls(vocab=c["vocab_size"], d=c["hidden_size"], layers=c["num_hidden_layers"],
                   heads=c["num_attention_heads"], kv_heads=c["num_key_value_heads"], experts=c["num_local_experts"],
                   awake=c["num_experts_per_tok"], hidden=c["intermediate_size"], eps=c["rms_norm_eps"], theta=theta,
                   embedding_multiplier=c["embedding_multiplier"], residual_multiplier=c["residual_multiplier"],
                   attention_multiplier=c["attention_multiplier"], logits_scaling=c["logits_scaling"])

    def to_json(self):
        """A config.json in the hub's own 4.46 format, so transformers reads it the way it reads the real one."""
        c = json.loads((HERE / "config.json").read_text())
        c.update(vocab_size=self.vocab, hidden_size=self.d, num_hidden_layers=self.layers,
                 num_attention_heads=self.heads, num_key_value_heads=self.kv_heads, num_local_experts=self.experts,
                 num_experts_per_tok=self.awake, intermediate_size=self.hidden, rms_norm_eps=self.eps,
                 rope_theta=self.theta, embedding_multiplier=self.embedding_multiplier,
                 residual_multiplier=self.residual_multiplier, attention_multiplier=self.attention_multiplier,
                 logits_scaling=self.logits_scaling)
        return c


def tiny(**overrides):
    """The same shape at toy size, for tests: 32 experts, 8 awake, every multiplier as in the real model."""
    base = dict(vocab=512, d=64, layers=2, heads=4, kv_heads=2, hidden=32)
    base.update(overrides)
    return Config(**{**{f.name: getattr(Config(), f.name) for f in fields(Config)}, **base})


class RMSNorm(nn.Module):
    """HF 55-60: unit root-mean-square in float32, then a learned gain. No bias, eps 1e-6."""

    def __init__(self, d, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        x = x.float()
        return self.weight * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps))


def rotary(positions, head_dim, theta):
    """cos and sin for each position (HF 99, 105-108): two halves, not interleaved, as in Troupe."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    angles = positions.float()[:, None] * inv_freq[None, :]
    angles = torch.cat([angles, angles], dim=-1)
    return angles.cos(), angles.sin()


def rotate_half(x):
    half = x.shape[-1] // 2
    return torch.cat([-x[..., half:], x[..., :half]], dim=-1)


class Attention(nn.Module):
    """Causal attention with 16 query heads and 8 key-value heads (HF 263-327).

    Each key-value head is shared by two neighbouring query heads (HF 225-234). The scores are multiplied by
    attention_multiplier = 1/64 (HF 272), where Troupe and most models use 1/sqrt(head_dim) = 1/8.
    """

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        hd = cfg.head_dim
        self.q = nn.Linear(cfg.d, cfg.heads * hd, bias=False)
        self.k = nn.Linear(cfg.d, cfg.kv_heads * hd, bias=False)
        self.v = nn.Linear(cfg.d, cfg.kv_heads * hd, bias=False)
        self.o = nn.Linear(cfg.heads * hd, cfg.d, bias=False)

    def forward(self, x):
        B, T, _ = x.shape
        cfg, hd = self.cfg, self.cfg.head_dim
        q = self.q(x).view(B, T, cfg.heads, hd).transpose(1, 2)          # [B, 16, T, 64]
        k = self.k(x).view(B, T, cfg.kv_heads, hd).transpose(1, 2)       # [B, 8, T, 64]
        v = self.v(x).view(B, T, cfg.kv_heads, hd).transpose(1, 2)
        cos, sin = rotary(torch.arange(T, device=x.device), hd, cfg.theta)
        q, k = q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin
        share = cfg.heads // cfg.kv_heads                                 # 2 query heads per key-value head
        k, v = k.repeat_interleave(share, dim=1), v.repeat_interleave(share, dim=1)
        scores = (q @ k.transpose(-1, -2)) * cfg.attention_multiplier     # [B, 16, T, T]
        future = torch.ones(T, T, dtype=torch.bool, device=x.device).triu(1)
        scores = scores.masked_fill(future, float("-inf"))
        y = F.softmax(scores.float(), dim=-1) @ v
        return self.o(y.transpose(1, 2).reshape(B, T, -1))


class Mixture(nn.Module):
    """A router and 32 experts. Each token goes to the 8 experts with the largest scores.

    The experts are stored stacked, as in the checkpoint, but named as in Troupe's Expert:
        w1[e]  the gate,  [hidden, d]   first half of the checkpoint's input_linear[e]  (HF 166: chunk, gate first)
        w3[e]  the value, [hidden, d]   second half of input_linear[e]
        w2[e]  back out,  [d, hidden]   output_linear[e]
    so expert e computes w2[e]( silu(w1[e] x) * w3[e] x ), exactly Troupe's Expert (HF 166-168).
    """

    def __init__(self, cfg):
        super().__init__()
        self.awake = cfg.awake
        self.router = nn.Parameter(torch.empty(cfg.experts, cfg.d))      # HF 126: a plain matrix, no bias
        self.w1 = nn.Parameter(torch.empty(cfg.experts, cfg.hidden, cfg.d))
        self.w3 = nn.Parameter(torch.empty(cfg.experts, cfg.hidden, cfg.d))
        self.w2 = nn.Parameter(torch.empty(cfg.experts, cfg.d, cfg.hidden))

    def route(self, x):
        """32 scores, the 8 chosen experts (largest score first) and their 8 weights, in float32 (HF 129-131)."""
        scores = (x @ self.router.t()).float()                            # [N, 32]
        top_scores, chosen = scores.topk(self.awake, dim=-1)              # the same call as HF 130
        weights = F.softmax(top_scores, dim=-1)                           # over the 8 chosen only; they add to 1
        return scores, chosen, weights

    def forward(self, x):
        B, T, d = x.shape
        flat = x.reshape(-1, d)
        scores, chosen, weights = self.route(flat)
        out = torch.zeros_like(flat)
        for e in range(self.w1.shape[0]):                                 # a loop over experts, as in Troupe
            token, seat = torch.where(chosen == e)                        # who chose expert e, and in which place
            if token.numel() == 0:
                continue
            xe = flat[token]
            y = (F.silu(xe @ self.w1[e].t()) * (xe @ self.w3[e].t())) @ self.w2[e].t()
            out.index_add_(0, token, y * weights[token, seat, None])     # HF 169-170: weight, then add back
        routes = {"scores": scores.view(B, T, -1), "chosen": chosen.view(B, T, -1), "weights": weights.view(B, T, -1)}
        return out.view(B, T, d), routes


class Block(nn.Module):
    """HF 348-362. The only change from Troupe's block: each output is multiplied by 0.22 before it is added."""

    def __init__(self, cfg):
        super().__init__()
        self.m = cfg.residual_multiplier
        self.attn_norm = RMSNorm(cfg.d, cfg.eps)
        self.attn = Attention(cfg)
        self.ff_norm = RMSNorm(cfg.d, cfg.eps)
        self.ff = Mixture(cfg)

    def forward(self, h):
        h = h + self.attn(self.attn_norm(h)) * self.m                    # HF 357
        y, routes = self.ff(self.ff_norm(h))
        return h + y * self.m, routes                                     # HF 361


class Granite(nn.Module):
    """Embedding x 12, 24 blocks, a final norm, the embedding again (tied, CONFIG 30), logits / 6."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Parameter(torch.empty(cfg.vocab, cfg.d))
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.layers))
        self.norm = RMSNorm(cfg.d, cfg.eps)

    def random_init(self, std=0.02, seed=0):
        """For tests only: normal(std) everywhere, norms at 1. The real weights come from load()."""
        g = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for name, p in self.named_parameters():
                if p.dim() == 1:
                    p.fill_(1.0)
                else:
                    p.copy_(torch.randn(p.shape, generator=g) * std)
        return self

    def forward(self, ids):
        """ids [B, T] -> logits [B, T, vocab] and one dict of routes per layer (scores, chosen, weights)."""
        h = self.embed[ids] * self.cfg.embedding_multiplier              # HF 446
        routes = []
        for block in self.blocks:
            h, r = block(h)
            routes.append(r)
        logits = (self.norm(h) @ self.embed.t()) / self.cfg.logits_scaling   # HF 608-609
        return logits, routes


def count(cfg):
    """(stored, awake) by arithmetic. Awake counts the table once, attention, norms, the router and 8 experts."""
    hd = cfg.head_dim
    attention = cfg.d * cfg.heads * hd * 2 + cfg.d * cfg.kv_heads * hd * 2   # q and o, k and v
    expert = 3 * cfg.d * cfg.hidden
    per_layer = attention + 2 * cfg.d + cfg.experts * cfg.d                  # + two norms + router
    stored = cfg.vocab * cfg.d + cfg.d + cfg.layers * (per_layer + cfg.experts * expert)
    awake = cfg.vocab * cfg.d + cfg.d + cfg.layers * (per_layer + cfg.awake * expert)
    return stored, awake


# The checkpoint's names (CONFIG transformers_version 4.46.0) and transformers 5's names for the same tensors.
HUB = {"router": "block_sparse_moe.router.layer.weight", "in": "block_sparse_moe.input_linear.weight",
       "out": "block_sparse_moe.output_linear.weight"}
HF5 = {"router": "block_sparse_moe.router.weight", "in": "block_sparse_moe.experts.gate_up_proj",
       "out": "block_sparse_moe.experts.down_proj"}


def our_names(cfg, names=HUB):
    """Yield (checkpoint name, our parameter name, how to cut it) for every tensor."""
    yield "model.embed_tokens.weight", "embed", None
    yield "model.norm.weight", "norm.weight", None
    for i in range(cfg.layers):
        h, b = f"model.layers.{i}.", f"blocks.{i}."
        yield h + "input_layernorm.weight", b + "attn_norm.weight", None
        yield h + "post_attention_layernorm.weight", b + "ff_norm.weight", None
        for x in "qkvo":
            yield h + f"self_attn.{x}_proj.weight", b + f"attn.{x}.weight", None
        yield h + names["router"], b + "ff.router", None
        yield h + names["in"], b + "ff.w1", "first half"
        yield h + names["in"], b + "ff.w3", "second half"
        yield h + names["out"], b + "ff.w2", None


def load(folder, dtype=torch.float32):
    """Read config.json and the safetensors files directly (no transformers), one tensor at a time."""
    from safetensors import safe_open
    folder = Path(folder)
    cfg = Config.from_json(folder / "config.json")
    model = Granite(cfg).to(dtype)
    params = dict(model.named_parameters())
    files = sorted(folder.glob("*.safetensors"))
    where = {}
    for f in files:
        with safe_open(str(f), framework="pt") as s:
            for k in s.keys():
                where[k] = f
    names = HUB if any(k.endswith(HUB["in"]) for k in where) else HF5
    done = set()
    with torch.no_grad():
        for src, dst, cut in our_names(cfg, names):
            with safe_open(str(where[src]), framework="pt") as s:
                t = s.get_tensor(src)
            if cut == "first half":
                t = t[:, :cfg.hidden]
            elif cut == "second half":
                t = t[:, cfg.hidden:]
            assert params[dst].shape == t.shape, (src, dst, tuple(t.shape), tuple(params[dst].shape))
            params[dst].copy_(t.to(dtype))
            done.add(dst)
    assert done == set(params), set(params) - done
    extra = set(where) - {src for src, _, _ in our_names(cfg, names)} - {"lm_head.weight"}
    assert not extra, f"tensors we do not use: {sorted(extra)[:5]}"
    return model.eval()


def save_hub_format(model, folder):
    """Write a model as the hub stores Granite (4.46 names, config.json), so both loaders can read it."""
    from safetensors.torch import save_file
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    p = dict(model.named_parameters())
    out = {}
    for src, dst, cut in our_names(model.cfg, HUB):
        if cut == "first half":
            out[src] = torch.cat([p[dst].detach(), p[dst.replace("w1", "w3")].detach()], dim=1).contiguous()
        elif cut is None:
            out[src] = p[dst].detach().contiguous()
    save_file(out, str(folder / "model.safetensors"), metadata={"format": "pt"})
    (folder / "config.json").write_text(json.dumps(model.cfg.to_json(), indent=2))
    return folder
