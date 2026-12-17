"""The multimodal projector: 64 patch tokens of width 256 in, 18 image vectors of width 384 out.

The language model (llm.py) reads vectors of width 384, and its context holds only 128 positions. The vision encoder
writes 64 vectors of width 256. The projector fixes both mismatches:

    patch tokens [B, 64, 256] -> the 8 × 8 grid [B, 8, 8, 256]
      -> pixel shuffle  [B, 16, 1024]   each 2 × 2 block of neighbours becomes one token: 4 times fewer tokens,
                                        and the same 16,384 numbers, regrouped (nothing is thrown away)
      -> LayerNorm -> Linear 1024 → 384 -> GELU -> Linear 384 → 384      [B, 16, 384]
      -> × scale, between the learned image-start and image-end embeddings   [B, 18, 384]

The 16 in the middle are image tokens: vectors in the language model's embedding space that are no word of its vocabulary.
544,256 parameters.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def pixel_shuffle(grid: torch.Tensor, factor: int = 2) -> torch.Tensor:
    """[B, g, g, D] -> [B, (g/f)², f·f·D]. Each f × f block of neighbouring tokens is concatenated into one token, in
    the order top-left, top-right, bottom-left, bottom-right; the blocks themselves are in row-major order."""
    B, g, _, D = grid.shape
    s = g // factor
    x = grid.reshape(B, s, factor, s, factor, D)   # [B, block row, row in block, block col, col in block, D]
    x = x.permute(0, 1, 3, 2, 4, 5)                # [B, block row, block col, row in block, col in block, D]
    return x.reshape(B, s * s, factor * factor * D)


def pixel_unshuffle(tokens: torch.Tensor, factor: int = 2) -> torch.Tensor:
    """The exact inverse of pixel_shuffle: [B, (g/f)², f·f·D] -> [B, g, g, D]."""
    B, n, C = tokens.shape
    s, D = int(n ** 0.5), C // (factor * factor)
    x = tokens.reshape(B, s, s, factor, factor, D).permute(0, 1, 3, 2, 4, 5)
    return x.reshape(B, s * factor, s * factor, D)


class Projector(nn.Module):
    def __init__(self, d_in: int = 256, d_model: int = 384, factor: int = 2):
        super().__init__()
        self.factor = factor
        d_cat = d_in * factor * factor                         # 1,024
        self.norm = nn.LayerNorm(d_cat)
        self.fc1 = nn.Linear(d_cat, d_model)
        self.fc2 = nn.Linear(d_model, d_model)
        self.image_start = nn.Parameter(torch.randn(d_model) * 0.02)   # marks where the image begins in the input
        self.image_end = nn.Parameter(torch.randn(d_model) * 0.02)     # ... and where it ends
        # One fixed number, set once before stage 1 (match_rms): it makes the image tokens start out as large (in
        # root-mean-square) as the language model's own word embeddings. It is a buffer: saved, never trained.
        self.register_buffer("scale", torch.ones(()))

    def forward(self, patch_tokens: torch.Tensor) -> torch.Tensor:
        """patch tokens [B, 64, 256] -> image vectors [B, 18, 384]: image start, 16 image tokens, image end."""
        B, N, D = patch_tokens.shape
        g = int(N ** 0.5)
        x = pixel_shuffle(patch_tokens.reshape(B, g, g, D), self.factor)          # [B, 16, 1024]
        x = self.fc2(F.gelu(self.fc1(self.norm(x)), approximate="tanh")) * self.scale
        start = (self.image_start * self.scale).expand(B, 1, -1)
        end = (self.image_end * self.scale).expand(B, 1, -1)
        return torch.cat([start, x, end], dim=1)

    @torch.no_grad()
    def match_rms(self, patch_tokens: torch.Tensor, target_rms: float) -> float:
        """Set `scale` so the 16 image tokens' root-mean-square equals `target_rms` (the word embeddings')."""
        self.scale.fill_(1.0)
        rms = self(patch_tokens)[:, 1:-1].pow(2).mean().sqrt().item()
        self.scale.fill_(target_rms / rms)
        return target_rms / rms
