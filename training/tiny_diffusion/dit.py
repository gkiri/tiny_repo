"""dit.py - the doodle transformer that denoises (Z3, Z4), shared by DoodleFlow and DoodleDiffusion.

One net, two products. DoodleFlow trains it to return an arrow (flow.py); DoodleDiffusion trains the very
same net to return the noise (ddpm.py). Same size, same doodles, same compute, so a learner who takes both
compares two objectives, not two networks.

It is Tiny ViT's transformer with three changes (Z3):
  1. Patches in and patches out. The answer is a picture, so the last layer turns every token back into its
     4x4 patch (unpatchify), and no token is masked: every patch may look at every patch.
  2. A condition. The time t and the class y become one vector c, which sets a scale, a shift and a gate on
     every residual branch (adaLN-zero). The gates start at zero, so each new block starts as the identity.
     Class 10 is the null class, "no class": label dropout (drop_labels) teaches the net to answer without
     one, and guidance needs that answer.
  3. The hero's small-model recipe (pico-faces' DiT, Tiny Flow Matching R12): RMSNorm, qk-RMSNorm, ReLU^2 and
     fixed 2-D sin-cos positions.

Shapes: B = batch, N = 49 tokens (a 7x7 grid of 4x4 patches), D = width, P = 16 numbers per patch.

The size, and why (DitConfig's defaults: patch 4, width 64, depth 4, 4 heads, MLP ratio 4):
  - 318,352 parameters, and 11,078,144 multiply-adds per pass at batch 1 (multiply_adds below).
  - Patch 4 is Tiny ViT's: 49 tokens keep attention small (a 49x49 table per head), and Tiny ViT graduates
    meet the same patches. Patch 2 would mean 196 tokens and a 16x bigger attention table.
  - Width 64 and depth 4 keep one pass under 20 million multiply-adds, the budget of the browser and Pi
    engines, so a guided K = 8 doodle (16 passes) is about 0.18 GMAC, and a training step at batch 128 (about
    three passes' work per image) is about 4.3 GMAC: a fraction of a second on a laptop CPU, so a 15-minute
    CPU run takes thousands of steps (our probe run measured the real number).
  - Four heads of width 16, an MLP 4x wide, and the time features as wide as the net: pico-faces' proportions
    at half its width and a third of its depth.
"""
from dataclasses import dataclass
import math

import torch
from torch import nn
import torch.nn.functional as F


@dataclass(frozen=True)
class DitConfig:
    image_size: int = 28
    patch_size: int = 4
    channels: int = 1
    width: int = 64
    depth: int = 4
    heads: int = 4
    mlp_ratio: int = 4
    num_classes: int = 10  # one more row is added for the null class

    def __post_init__(self):
        if self.image_size % self.patch_size:
            raise ValueError("image_size must be divisible by patch_size")
        if self.width % self.heads or self.width % 4:
            raise ValueError("width must be divisible by heads and by 4 (the 2-D positions)")

    @property
    def grid(self):
        return self.image_size // self.patch_size  # 7 patches per side

    @property
    def patch_width(self):
        return self.channels * self.patch_size ** 2  # 16 numbers per patch


NUM_CLASSES = DitConfig.num_classes
NULL_CLASS = NUM_CLASSES  # index 10: "no class", the answer guidance compares against


def drop_labels(labels, p=0.1, generator=None):
    """Label dropout: replace each label by the null class with probability p (10 %, as pico-faces).

    The same net then learns both answers, with the class and without it; guidance needs both.
    """
    drop = torch.rand(labels.shape, generator=generator, device=labels.device) < p
    return torch.where(drop, torch.full_like(labels, NULL_CLASS), labels)


# --- patches: the same order as Tiny ViT's patchify (and pico-faces') ---------------------------------------------------

def patchify(images, patch_size):
    """[B,C,H,W] -> [B, tokens, C*P*P]: patches row by row; inside a patch, channel, then row, then column."""
    batch, channels, height, width = images.shape
    rows, cols = height // patch_size, width // patch_size
    patches = images.reshape(batch, channels, rows, patch_size, cols, patch_size)
    patches = patches.permute(0, 2, 4, 1, 3, 5)  # [B, rows, cols, C, py, px]
    return patches.reshape(batch, rows * cols, channels * patch_size * patch_size)


def unpatchify(patches, image_size, patch_size, channels=1):
    """[B, tokens, C*P*P] -> [B,C,H,W]: the exact inverse of patchify (no number changes)."""
    grid = image_size // patch_size
    images = patches.reshape(patches.shape[0], grid, grid, channels, patch_size, patch_size)
    images = images.permute(0, 3, 1, 4, 2, 5)  # [B, C, rows, py, cols, px]
    return images.reshape(patches.shape[0], channels, image_size, image_size)


# --- what tells the net where and when ----------------------------------------------------------------------------------

def sincos_positions(width, grid):
    """Fixed 2-D sin-cos positions, [grid*grid, width]: the first half of the channels says the row,
    the second half the column, each as sines and cosines at width/4 frequencies (no learned table)."""
    quarter = width // 4
    omega = 1.0 / 10000 ** (torch.arange(quarter, dtype=torch.float64) / quarter)
    rows, cols = torch.meshgrid(torch.arange(grid), torch.arange(grid), indexing="ij")

    def encode(position):
        angles = position.reshape(-1, 1).double() * omega[None]
        return torch.cat([angles.sin(), angles.cos()], dim=1)

    return torch.cat([encode(rows), encode(cols)], dim=1).float()


def time_embedding(t, width, max_period=10000):
    """t in [0, 1] (1 = pure noise) -> [B, width]: cosines and sines of t*1000 at width/2 frequencies.

    The factor 1000 is pico-faces' (and DDPM's): DoodleDiffusion passes step/1000, so the net sees its
    step count itself; DoodleFlow passes its own t.
    """
    half = width // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, dtype=torch.float32, device=t.device) / half)
    angles = t.float()[:, None] * freqs[None] * 1000.0
    return torch.cat([angles.cos(), angles.sin()], dim=-1)


# --- the parts of a block -----------------------------------------------------------------------------------------------

class RMSNorm(nn.Module):
    """Divide each token by its root-mean-square. Unlike LayerNorm, no mean is subtracted (one step fewer).

    learnable=False when adaLN supplies the scale instead (in the blocks and before the last layer).
    """

    def __init__(self, width, learnable=True, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(width)) if learnable else None

    def forward(self, x):
        x = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x if self.weight is None else x * self.weight


class ReLU2(nn.Module):
    """ReLU, squared: as smooth as needed, and zero for every negative input (pico-faces' choice)."""

    def forward(self, x):
        return F.relu(x).square()


class Attention(nn.Module):
    """Unmasked multi-head self-attention, with qk-RMSNorm.

    Each head's queries and keys are RMS-normalised before the dot product, which bounds the scores, so the
    softmax stays tame (pico-faces needs that for its integer softmax; we keep its recipe).
    """

    def __init__(self, width, heads):
        super().__init__()
        self.heads, self.head_width = heads, width // heads
        self.qkv = nn.Linear(width, 3 * width)
        self.q_norm = RMSNorm(self.head_width)
        self.k_norm = RMSNorm(self.head_width)
        self.out = nn.Linear(width, width)

    def forward(self, x):  # x: [B, N, D]
        batch, tokens, width = x.shape
        qkv = self.qkv(x).reshape(batch, tokens, 3, self.heads, self.head_width)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)  # each [B, heads, N, D/heads]
        q, k = self.q_norm(q), self.k_norm(k)
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_width)  # [B, heads, N, N]
        mixed = scores.softmax(dim=-1) @ v
        return self.out(mixed.transpose(1, 2).reshape(batch, tokens, width))


class AdaLNZeroBlock(nn.Module):
    """A transformer block whose norms are set by the condition c, with a gate on each branch.

    From c, one layer makes six numbers per channel: a scale, a shift and a gate for the attention branch,
    and the same three for the MLP branch. That layer starts at zero, so at init every gate is shut and
    the block returns its input unchanged: a new block starts by doing nothing, and training opens it.
    """

    def __init__(self, width, heads, mlp_ratio=4):
        super().__init__()
        self.norm1 = RMSNorm(width, learnable=False)
        self.attention = Attention(width, heads)
        self.norm2 = RMSNorm(width, learnable=False)
        self.mlp = nn.Sequential(nn.Linear(width, mlp_ratio * width), ReLU2(), nn.Linear(mlp_ratio * width, width))
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, 6 * width))
        nn.init.zeros_(self.modulation[1].weight)  # adaLN-zero: scale 0 (so 1 + 0 = 1), shift 0 and, above all, gate 0
        nn.init.zeros_(self.modulation[1].bias)

    def forward(self, x, c):  # x: [B, N, D], c: [B, D]
        scale1, shift1, gate1, scale2, shift2, gate2 = self.modulation(c)[:, None].chunk(6, dim=-1)
        x = x + gate1 * self.attention(self.norm1(x) * (1 + scale1) + shift1)
        x = x + gate2 * self.mlp(self.norm2(x) * (1 + scale2) + shift2)
        return x


# --- the whole net ------------------------------------------------------------------------------------------------------

class DoodleDiT(nn.Module):
    """(noisy doodles z, time t, class y) -> one picture-sized answer: an arrow (flow) or the noise (ddpm)."""

    def __init__(self, config=None):
        super().__init__()
        cfg = self.config = config or DitConfig()
        self.patch_embedding = nn.Linear(cfg.patch_width, cfg.width)
        self.register_buffer("positions", sincos_positions(cfg.width, cfg.grid)[None], persistent=False)
        self.time_mlp = nn.Sequential(nn.Linear(cfg.width, cfg.width), nn.SiLU(), nn.Linear(cfg.width, cfg.width))
        self.class_embedding = nn.Embedding(cfg.num_classes + 1, cfg.width)  # the last row is the null class
        nn.init.normal_(self.class_embedding.weight, std=0.02)
        self.blocks = nn.ModuleList(AdaLNZeroBlock(cfg.width, cfg.heads, cfg.mlp_ratio) for _ in range(cfg.depth))
        self.final_norm = RMSNorm(cfg.width, learnable=False)
        self.final_modulation = nn.Sequential(nn.SiLU(), nn.Linear(cfg.width, 2 * cfg.width))
        self.final = nn.Linear(cfg.width, cfg.patch_width)
        for layer in (self.final_modulation[1], self.final):  # the first answer is 0 everywhere
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def condition(self, t, y):
        """One vector per image that says when (t) and what (y): [B, D]."""
        return self.time_mlp(time_embedding(t, self.config.width)) + self.class_embedding(y)

    def forward(self, z, t, y):
        """z: [B,1,28,28] noisy doodles; t: [B] in [0, 1], 1 = pure noise; y: [B] classes (NULL_CLASS = none)."""
        cfg = self.config
        c = self.condition(t, y)  # [B, D]: the condition every block reads
        x = self.patch_embedding(patchify(z, cfg.patch_size)) + self.positions  # [B, N, D]
        for block in self.blocks:
            x = block(x, c)
        scale, shift = self.final_modulation(c)[:, None].chunk(2, dim=-1)
        x = self.final(self.final_norm(x) * (1 + scale) + shift)  # [B, N, P]
        return unpatchify(x, cfg.image_size, cfg.patch_size, cfg.channels)


def parameter_count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def multiply_adds(config=None):
    """Multiply-adds in one forward pass for one image: the matrix products only (R8: cost = K x passes x this)."""
    cfg = config or DitConfig()
    n, d, p = cfg.grid ** 2, cfg.width, cfg.patch_width
    block = (d * 6 * d  # the modulation layer (once per image)
             + n * d * 3 * d  # queries, keys and values
             + 2 * n * n * d  # scores, then mixing the values (all heads together)
             + n * d * d  # the attention's output layer
             + 2 * n * d * cfg.mlp_ratio * d)  # the MLP's two layers
    return (n * p * d  # patch embedding
            + 2 * d * d  # time MLP
            + cfg.depth * block
            + d * 2 * d + n * d * p)  # final modulation and the last layer
