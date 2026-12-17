"""The vision encoder: a Vision Transformer (ViT) that turns one 256 × 256 image into 64 patch tokens.

B = batch, N = patch tokens (64), D = width (256), H = attention heads (4), d = one head's width (64).

    image [B, 3, 256, 256]  (pixels normalised to [-1, 1])
      -> patchify            [B, 64, 3072]   an 8 × 8 grid of 32 × 32 patches, each flattened
      -> patch embedding     [B, 64, 256]    one Linear layer
      +  position embeddings [1, 64, 256]    one learned vector per grid cell
      -> 8 encoder blocks    [B, 64, 256]    self-attention, then an MLP, each with a residual add
      -> LayerNorm           [B, 64, 256]    the patch tokens

There is no class token: the 64 output tokens are the 8 x 8 grid the multimodal projector reads (projector.py),
one token per patch, each in its patch's place (the source, vlm/eye.py: "the 64 output tokens ARE the 8 x 8 grid").

7,121,664 parameters. The course pre-trains it from scratch on rendered images (unit 2) and then
keeps it frozen.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

MEAN = STD = 0.5          # a pixel x in [0, 1] enters the model as (x - 0.5) / 0.5, in [-1, 1]


@dataclass(frozen=True)
class VisionConfig:
    image_size: int = 256
    patch_size: int = 32
    channels: int = 3
    width: int = 256      # D: the width of every patch token
    depth: int = 8        # encoder blocks
    heads: int = 4        # attention heads per block (each 64 wide)
    mlp_ratio: int = 4    # the MLP's hidden layer is 4 × 256 = 1,024 wide

    @property
    def grid(self) -> int:
        return self.image_size // self.patch_size              # 8 patches per side

    @property
    def patch_dim(self) -> int:
        return self.channels * self.patch_size ** 2            # 3 × 32 × 32 = 3,072 numbers per patch


def patchify(images: torch.Tensor, patch_size: int) -> torch.Tensor:
    """[B, C, S, S] -> [B, N, P·P·C]. Patches in row-major order (left to right, then top to bottom); inside a patch,
    pixel rows, then pixel columns, then the colour (red, green, blue) innermost."""
    B, C, S, _ = images.shape
    g = S // patch_size
    x = images.reshape(B, C, g, patch_size, g, patch_size)    # [B, colour, grid row, pixel row, grid col, pixel col]
    x = x.permute(0, 2, 4, 3, 5, 1)                          # [B, grid row, grid col, pixel row, pixel col, colour]
    return x.reshape(B, g * g, patch_size * patch_size * C)


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Scaled dot-product attention, [B, H, N, d] each. Every patch token's query is compared with every patch
    token's key (no mask: an encoder sees the whole image), the scores are divided by √d and turned into weights by
    softmax, and the output is the weighted sum of the values."""
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])  # [B, H, N, N]
    return scores.softmax(dim=-1) @ v                          # [B, H, N, d]


class SelfAttention(nn.Module):
    def __init__(self, width: int, heads: int):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(width, 3 * width)                 # the queries, keys and values, side by side
        self.out = nn.Linear(width, width)                     # mixes the heads back together

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape
        q, k, v = self.qkv(x).reshape(B, N, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        return self.out(attention(q, k, v).transpose(1, 2).reshape(B, N, D))


class MLP(nn.Module):
    def __init__(self, width: int, hidden: int):
        super().__init__()
        self.fc1 = nn.Linear(width, hidden)
        self.fc2 = nn.Linear(hidden, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x), approximate="tanh"))   # GELU (its tanh form), applied to each token alone


class EncoderBlock(nn.Module):
    """A pre-LN transformer encoder block: x + attention(LayerNorm(x)), then x + MLP(LayerNorm(x))."""

    def __init__(self, cfg: VisionConfig):
        super().__init__()
        self.norm1 = nn.LayerNorm(cfg.width)
        self.attn = SelfAttention(cfg.width, cfg.heads)
        self.norm2 = nn.LayerNorm(cfg.width)
        self.mlp = MLP(cfg.width, cfg.mlp_ratio * cfg.width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))                       # tokens exchange information
        return x + self.mlp(self.norm2(x))                     # each token is processed on its own


class VisionEncoder(nn.Module):
    def __init__(self, cfg: VisionConfig = VisionConfig()):
        super().__init__()
        self.cfg = cfg
        self.patch_embedding = nn.Linear(cfg.patch_dim, cfg.width)
        self.position_embedding = nn.Parameter(torch.zeros(1, cfg.grid ** 2, cfg.width))
        self.blocks = nn.ModuleList(EncoderBlock(cfg) for _ in range(cfg.depth))
        self.norm = nn.LayerNorm(cfg.width)
        # the starting weights for training from scratch: small random numbers, biases at zero
        nn.init.trunc_normal_(self.position_embedding, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                nn.init.zeros_(m.bias)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """images [B, 3, 256, 256], normalised -> patch tokens [B, 64, 256]."""
        x = self.patch_embedding(patchify(images, self.cfg.patch_size)) + self.position_embedding
        for block in self.blocks:
            x = block(x)
        return self.norm(x)


def preprocess(image, size: int = 256) -> torch.Tensor:
    """A PIL image -> [1, 3, size, size], normalised. Training saw 256 px renders; another size is resized (bicubic)."""
    import numpy as np

    x = torch.from_numpy(np.asarray(image.convert("RGB"), dtype=np.float32) / 255).permute(2, 0, 1).unsqueeze(0)
    if x.shape[-1] != size or x.shape[-2] != size:
        x = F.interpolate(x, size=(size, size), mode="bicubic", align_corners=False).clamp(0, 1)
    return (x - MEAN) / STD
