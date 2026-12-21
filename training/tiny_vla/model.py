"""model.py - the Tiny VLA trunk: it looks and reads, once per plan (SPEC §6).

Tiny VLA has the pi0 pattern (R2): a trunk that looks at the picture and reads the sentence, and a smaller action
expert (expert.py) that turns noise into the next 8 commands while reading the trunk at every layer. This file holds
the trunk and the small parts both halves share.

The trunk's tokens, in order (162 in all; openpi calls them the "prefix"):
  - 144 image patches: the 96 x 96 picture cut into 8 x 8 x 3 squares, one linear layer each, plus a learned row
    vector and a learned column vector (learned 2-D positions);
  - 16 words: a learned vector per word and per position; padding is masked out;
  - 1 robot state: (x, y, magnet), already scaled to [-1, 1] by data.py, through one linear layer;
  - 1 "where" token: a learned vector that the pointing heads read (pointing.py).

Six pre-norm blocks, width 192, 6 heads of 32, MLP 4x: the "small" size the course uses (SPEC ruling 4; the first
design, "base", was width 256 with 8 heads). Every token reads every token except padding. **The trunk
never sees an action**: nothing it computes depends on the commands, so it runs once per plan and its keys and
values are cached while the expert repeats (expert.py proves the cache changes nothing).

Names follow openpi (src/openpi/models/pi0.py, gemma.py) where it has one: embed_prefix, make_attn_mask,
pre_attention_norm, pre_ffw_norm, posemb_sincos. A learner can open openpi next to this file.

Choices the spec left open, recorded here:
  - RMSNorm (learnable scale) and a GELU (tanh) MLP, as Gemma; no qk-norm, as openpi.
  - Word positions are learned. Without them the held-out sentences of check 4 ("in the P tray put the C S") would
    be the same bag of words as the training ones, and check 4 would test nothing.
  - The pixels enter as x / 127.5 - 1, in [-1, 1].
  - A padded word's own row still attends (to the valid tokens): only its key is masked. openpi masks the row too
    and avoids a NaN with a large negative number; our way needs no special number. A padded token is never read.
  - stem="conv" swaps the one linear layer for a small convolutional stem (SPEC §9 item 3's fallback): the same 144
    tokens, so nothing downstream changes. The default is "patch".

Shapes: B = batch, N = 162 prefix tokens, D = 192, H = 6 heads, d = 32 per head (small; base has D = 256, H = 8).
"""
from dataclasses import dataclass
import math

import torch
from torch import nn
import torch.nn.functional as F

from . import words
from .pointing import PatchMarks, PointingHead


# Two trunk sizes (SPEC §9 ruling 2). Heads stay 32 wide in both; the expert keeps its width, depth and everything
# else, and its queries, keys and values follow the trunk's heads (so the expert's attention is 192 wide in small).
SIZES = {"base": {"width": 256, "heads": 8}, "small": {"width": 192, "heads": 6}}


@dataclass(frozen=True)
class VLAConfig:
    image_size: int = 96
    patch_size: int = 8
    channels: int = 3
    max_words: int = 16
    vocab_size: int = len(words.VOCAB)  # every word of words.py plus <pad> and <unk>, read from it (never typed here)
    pad_id: int = words.PAD  # words.py's padding index
    state_dim: int = 3  # x, y, magnet
    size: str = "small"  # "small" (chosen by SPEC §9 ruling 4) or "base": sets width and heads (SIZES)
    width: int = None
    depth: int = 6
    heads: int = None
    mlp_ratio: int = 4
    mark_after: int = 3  # pointing after this block (marks added back) and after the last block
    expert_width: int = 128
    expert_mlp_ratio: int = 4
    horizon: int = 8  # commands per chunk
    action_dim: int = 3  # dx, dy, magnet
    stem: str = "patch"  # "patch" (the spec) or "conv" (the fallback of SPEC §9 item 3)

    def __post_init__(self):
        if self.size not in SIZES:
            raise ValueError(f"size is one of {sorted(SIZES)}, not {self.size!r}")
        for name, value in SIZES[self.size].items():
            if getattr(self, name) is None:
                object.__setattr__(self, name, value)  # frozen: fill the size's own value once, here
            elif getattr(self, name) != value:
                raise ValueError(f"size {self.size!r} has {name} {value}, not {getattr(self, name)}")
        if self.image_size % self.patch_size:
            raise ValueError("image_size must be divisible by patch_size")
        if self.width % self.heads:
            raise ValueError("width must be divisible by heads")
        if not 1 <= self.mark_after < self.depth:
            raise ValueError("the first pointing site must sit inside the trunk")
        if self.stem not in ("patch", "conv"):
            raise ValueError("stem is 'patch' or 'conv'")

    @classmethod
    def from_run(cls, run_config):
        """The model a train.py checkpoint was built with: its "config" names the size and the stem (older
        checkpoints, from before sizes existed, are base: the size was base then)."""
        return cls(size=run_config.get("size") or "base", stem=run_config.get("stem") or "patch")

    @property
    def grid(self):
        return self.image_size // self.patch_size  # 12 patches per side

    @property
    def num_patches(self):
        return self.grid ** 2  # 144

    @property
    def patch_width(self):
        return self.patch_size ** 2 * self.channels  # 192 numbers per patch

    @property
    def head_width(self):
        return self.width // self.heads  # 32

    @property
    def prefix_len(self):
        return self.num_patches + self.max_words + 2  # 162: patches, words, state, where

    @property
    def state_index(self):
        return self.num_patches + self.max_words  # 160

    @property
    def where_index(self):
        return self.prefix_len - 1  # 161


# --- small parts both halves use -----------------------------------------------------------------------------------------

class RMSNorm(nn.Module):
    """Divide each token by its root-mean-square, then (if learnable) scale each channel. Gemma's norm.

    learnable=False when adaptive layer norm supplies the scale and shift instead (the expert's blocks).
    """

    def __init__(self, width, learnable=True, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(width)) if learnable else None

    def forward(self, x):
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        x = x.to(dtype)
        return x if self.weight is None else x * self.weight.to(dtype)


class MLP(nn.Module):
    """Two linear layers with a GELU between them, `ratio` times wider in the middle."""

    def __init__(self, width, ratio):
        super().__init__()
        self.up = nn.Linear(width, ratio * width)
        self.down = nn.Linear(ratio * width, width)

    def forward(self, x):
        return self.down(F.gelu(self.up(x), approximate="tanh"))


def split_heads(x, heads):
    """[B, N, H*d] -> [B, H, N, d]."""
    batch, tokens, width = x.shape
    return x.reshape(batch, tokens, heads, width // heads).transpose(1, 2)


def merge_heads(x):
    """[B, H, N, d] -> [B, N, H*d]."""
    batch, heads, tokens, head_width = x.shape
    return x.transpose(1, 2).reshape(batch, tokens, heads * head_width)


def attend(q, k, v, mask):
    """softmax(q k^T / sqrt(d), masked) v for every head at once.

    q: [B, H, Nq, d]; k, v: [B, H, Nk, d]; mask: bool [B, Nq or 1, Nk], True = this query may read this key.
    Every query row must keep at least one key (the patches always do).
    """
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None])


def make_attn_mask(input_mask, mask_ar):
    """openpi's make_attn_mask (pi0.py): bool [B, N, N], True where query i may read key j.

    input_mask: bool [B, N], False for padding. mask_ar: int [N] or [B, N]. Tokens are grouped into blocks: a 1 in
    mask_ar starts a new block. A token reads its own block and every earlier block, never a later one. For Tiny VLA
    the blocks are [the trunk's 162 tokens] [the expert's state] [the 8 action tokens], so the trunk never reads the
    expert, the state reads the trunk and itself, and the actions read everything.

    One change from openpi: padded *queries* keep their row (see the module docstring); only padded keys are masked.
    """
    mask_ar = torch.as_tensor(mask_ar, device=input_mask.device).broadcast_to(input_mask.shape)
    cumsum = mask_ar.long().cumsum(dim=1)
    attn_mask = cumsum[:, None, :] <= cumsum[:, :, None]
    return attn_mask & input_mask[:, None, :]


def posemb_sincos(t, width, min_period=4e-3, max_period=4.0):
    """openpi's posemb_sincos (pi0.py): time t [B] -> [B, width], sines and cosines at periods from 4e-3 to 4.

    The flow head passes its time t in [0, 1]; the other three heads pass t = 0 always (SPEC §6).
    """
    fraction = torch.linspace(0.0, 1.0, width // 2, device=t.device, dtype=torch.float32)
    period = min_period * (max_period / min_period) ** fraction
    angle = t.float()[:, None] / period[None, :] * 2 * math.pi
    return torch.cat([angle.sin(), angle.cos()], dim=-1)


def patchify(image, patch_size):
    """uint8 [B, H, W, 3] (as the camera gives it) -> [B, tokens, P*P*3] floats in [-1, 1].

    Patches row by row; inside a patch, pixel row, then pixel column, then channel (the camera's own order).
    """
    batch, height, width, channels = image.shape
    rows, cols = height // patch_size, width // patch_size
    x = image.float() / 127.5 - 1.0
    x = x.reshape(batch, rows, patch_size, cols, patch_size, channels).permute(0, 1, 3, 2, 4, 5)
    return x.reshape(batch, rows * cols, patch_size * patch_size * channels)


class ConvStem(nn.Module):
    """The fallback stem (SPEC §9 item 3): three small convolutions, then one token per 8 x 8 cell, as before.

    Each token then sees a little past its own patch edges, which helps a badge cut by a patch border.
    """

    def __init__(self, width, channels=3):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(channels, 32, 3, stride=2, padding=1), nn.GELU(approximate="tanh"),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.GELU(approximate="tanh"),
            nn.Conv2d(64, width, 3, stride=2, padding=1))

    def forward(self, image):
        x = image.float().permute(0, 3, 1, 2) / 127.5 - 1.0  # [B, 3, 96, 96]
        return self.layers(x).flatten(2).transpose(1, 2)  # [B, 144, D]


# --- the trunk ------------------------------------------------------------------------------------------------------------

class TrunkBlock(nn.Module):
    """One pre-norm block. Split in two halves so the expert can join its attention (expert.py, joint_forward):

    qkv(x)            -> the queries, keys and values of this layer (the keys and values are what the cache keeps);
    finish(x, mixed)  -> the residual after attention, then the MLP.
    """

    def __init__(self, width, heads, mlp_ratio):
        super().__init__()
        self.heads = heads
        self.pre_attention_norm = RMSNorm(width)
        self.qkv_proj = nn.Linear(width, 3 * width)
        self.attn_out = nn.Linear(width, width)
        self.pre_ffw_norm = RMSNorm(width)
        self.mlp = MLP(width, mlp_ratio)

    def qkv(self, x):
        q, k, v = self.qkv_proj(self.pre_attention_norm(x)).chunk(3, dim=-1)
        return split_heads(q, self.heads), split_heads(k, self.heads), split_heads(v, self.heads)

    def finish(self, x, mixed):
        x = x + self.attn_out(merge_heads(mixed))
        return x + self.mlp(self.pre_ffw_norm(x))

    def forward(self, x, mask):
        q, k, v = self.qkv(x)
        return self.finish(x, attend(q, k, v, mask)), (k, v)


@dataclass
class TrunkOutput:
    """What the expert needs from one trunk pass, and what the pointing loss needs.

    keys[l], values[l]: [B, H, N, d], the trunk's keys and values at layer l (the cache).
    prefix_mask: bool [B, N], False on padded words.
    points: [(logits [B, 2, 144], offsets [B, 2, 144, 2])] after block 3 and after block 6.
    hidden: [B, N, D], the last block's output (only tests and the pointing heads read it).
    """
    keys: list
    values: list
    prefix_mask: torch.Tensor
    points: list
    hidden: torch.Tensor


class Trunk(nn.Module):
    """(image, words, state) -> TrunkOutput. Never sees an action."""

    def __init__(self, config=None):
        super().__init__()
        cfg = self.config = config or VLAConfig()
        d = cfg.width
        if cfg.stem == "patch":
            self.patch_embedding = nn.Linear(cfg.patch_width, d)
        else:
            self.conv_stem = ConvStem(d, cfg.channels)
        self.patch_row = nn.Parameter(torch.randn(cfg.grid, d) * 0.02)  # learned 2-D positions: a row vector...
        self.patch_col = nn.Parameter(torch.randn(cfg.grid, d) * 0.02)  # ...plus a column vector per patch
        self.word_embedding = nn.Embedding(cfg.vocab_size, d)
        self.word_position = nn.Parameter(torch.randn(cfg.max_words, d) * 0.02)
        self.state_proj = nn.Linear(cfg.state_dim, d)
        self.where = nn.Parameter(torch.randn(d) * 0.02)
        nn.init.normal_(self.word_embedding.weight, std=0.02)
        self.blocks = nn.ModuleList(TrunkBlock(d, cfg.heads, cfg.mlp_ratio) for _ in range(cfg.depth))
        self.point_norms = nn.ModuleList(RMSNorm(d) for _ in range(2))
        self.pointing = nn.ModuleList(PointingHead(d) for _ in range(2))  # after block 3, after block 6
        self.marks = PatchMarks(d)

    def embed_prefix(self, image, words, state):
        """The 162 trunk tokens [B, N, D] and their mask [B, N] (False on padded words)."""
        cfg = self.config
        if cfg.stem == "patch":
            patches = self.patch_embedding(patchify(image, cfg.patch_size))
        else:
            patches = self.conv_stem(image)
        positions = (self.patch_row[:, None, :] + self.patch_col[None, :, :]).reshape(cfg.num_patches, -1)
        patches = patches + positions
        words_x = self.word_embedding(words) + self.word_position
        state_x = self.state_proj(state.float())[:, None]
        where_x = self.where.expand(image.shape[0], 1, -1)
        tokens = torch.cat([patches, words_x, state_x, where_x], dim=1)
        valid = torch.ones(tokens.shape[:2], dtype=torch.bool, device=tokens.device)
        valid[:, cfg.num_patches:cfg.state_index] = words != cfg.pad_id
        return tokens, valid

    def point(self, site, x):
        """Pointing site 0 (after block 3) or 1 (after block 6): logits and offsets from the where token."""
        normed = self.point_norms[site](x)
        return self.pointing[site](normed[:, :self.config.num_patches], normed[:, self.config.where_index])

    def after_block(self, index, x):
        """Run after block `index` (0-based): the two pointing sites, and the marks after the first one."""
        cfg = self.config
        if index + 1 == cfg.mark_after:
            logits, offsets = self.point(0, x)
            patches = self.marks(x[:, :cfg.num_patches], logits)
            return torch.cat([patches, x[:, cfg.num_patches:]], dim=1), (logits, offsets)
        if index + 1 == cfg.depth:
            return x, self.point(1, x)
        return x, None

    def forward(self, image, words, state):
        x, valid = self.embed_prefix(image, words, state)
        mask = valid[:, None, :]  # every token reads every valid token (one row, broadcast to all queries)
        keys, values, points = [], [], []
        for index, block in enumerate(self.blocks):
            x, (k, v) = block(x, mask)
            keys.append(k)
            values.append(v)
            x, point = self.after_block(index, x)
            if point is not None:
                points.append(point)
        return TrunkOutput(keys, values, valid, points, x)


def parameter_count(module):
    return sum(p.numel() for p in module.parameters())
