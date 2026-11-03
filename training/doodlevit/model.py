# Vendored unchanged from the DoodleViT project (tinyvit_course/model.py, sha256 3445df8d63d9b8fb).
# The Tiny ViT course (ADR 0020) teaches this exact file; pin.py checks it reproduces the source model's logits.

"""The entire teaching model. B=batch, N=tokens, D=embedding width, H=heads.

The default model has 72,074 parameters. It uses ordinary PyTorch layers but
implements patchification and attention explicitly, without a Transformer helper.
"""

from dataclasses import dataclass
import math

import torch
from torch import nn


@dataclass(frozen=True)
class ModelConfig:
    image_size: int = 28
    patch_size: int = 4
    channels: int = 1
    embed_dim: int = 64
    depth: int = 2
    num_heads: int = 2
    mlp_ratio: int = 2
    num_classes: int = 10
    dropout: float = 0.1

    def __post_init__(self):
        for name in ("image_size", "patch_size", "channels", "embed_dim", "depth",
                     "num_heads", "mlp_ratio", "num_classes"):
            value = getattr(self, name)
            if not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.image_size % self.patch_size:
            raise ValueError("image_size must be divisible by patch_size")
        if self.embed_dim % self.num_heads:
            raise ValueError("embed_dim must be divisible by num_heads")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")


def patchify(images: torch.Tensor, patch_size: int) -> torch.Tensor:
    """[B,C,H,W] -> [B,number_of_patches,C*P*P], in row-major patch order."""
    if images.ndim != 4:
        raise ValueError("images must have shape [batch, channels, height, width]")
    batch, channels, height, width = images.shape
    if patch_size <= 0 or height % patch_size or width % patch_size:
        raise ValueError("patch_size must evenly divide height and width")
    grid_height, grid_width = height // patch_size, width // patch_size
    # Separate the patch grid from the pixels inside each patch.
    patches = images.reshape(batch, channels, grid_height, patch_size,
                             grid_width, patch_size)
    # Put grid dimensions first; flatten each patch in channel/row/column order.
    patches = patches.permute(0, 2, 4, 1, 3, 5)
    return patches.reshape(batch, grid_height * grid_width, -1)


def unpatchify(patches: torch.Tensor, image_size: int, patch_size: int,
              channels: int = 1) -> torch.Tensor:
    """Inverse of patchify for square images; useful for checking patch order."""
    if image_size <= 0 or patch_size <= 0 or image_size % patch_size:
        raise ValueError("image_size must be a positive multiple of patch_size")
    grid = image_size // patch_size
    if patches.ndim != 3 or patches.shape[1:] != (grid * grid, channels * patch_size**2):
        raise ValueError("patch shape does not match the requested image geometry")
    batch = patches.shape[0]
    images = patches.reshape(batch, grid, grid, channels, patch_size, patch_size)
    return images.permute(0, 3, 1, 4, 2, 5).reshape(batch, channels, image_size, image_size)


def scaled_attention(query, key, value, dropout=None):
    """[B,H,N,head_width] -> output of the same shape and [B,H,N,N] weights.

    Each row describes how one query token mixes information from all key tokens.
    The square-root scale uses the width of ONE head, not the full embedding.
    """
    scores = query @ key.transpose(-2, -1) / math.sqrt(query.shape[-1])
    weights = scores.softmax(dim=-1)
    applied_weights = weights if dropout is None else dropout(weights)
    return applied_weights @ value, weights


class PatchEmbedding(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.patch_size = config.patch_size
        patch_width = config.channels * config.patch_size**2
        self.projection = nn.Linear(patch_width, config.embed_dim)

    def forward(self, images):
        return self.projection(patchify(images, self.patch_size))


class MultiHeadAttention(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        if num_heads <= 0 or embed_dim % num_heads:
            raise ValueError("embed_dim must be divisible by positive num_heads")
        self.num_heads = num_heads
        self.head_width = embed_dim // num_heads
        self.query = nn.Linear(embed_dim, embed_dim)
        self.key = nn.Linear(embed_dim, embed_dim)
        self.value = nn.Linear(embed_dim, embed_dim)
        self.output = nn.Linear(embed_dim, embed_dim)
        self.attention_dropout = nn.Dropout(dropout)
        self.output_dropout = nn.Dropout(dropout)

    def split_heads(self, tokens):
        batch, length, _ = tokens.shape
        # [B,N,D] -> [B,N,H,D/H] -> [B,H,N,D/H]
        return tokens.reshape(batch, length, self.num_heads, self.head_width).transpose(1, 2)

    def forward(self, tokens, return_attention=False):
        query = self.split_heads(self.query(tokens))
        key = self.split_heads(self.key(tokens))
        value = self.split_heads(self.value(tokens))
        heads, weights = scaled_attention(query, key, value, self.attention_dropout)
        # Join the head features, preserving the original token order.
        combined = heads.transpose(1, 2).reshape(tokens.shape)
        output = self.output_dropout(self.output(combined))
        return (output, weights) if return_attention else output


class FeedForward(nn.Module):
    def __init__(self, embed_dim, mlp_ratio, dropout):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * mlp_ratio),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * mlp_ratio, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, tokens):
        return self.layers(tokens)


class TransformerBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.attention_norm = nn.LayerNorm(config.embed_dim, eps=1e-5)
        self.attention = MultiHeadAttention(config.embed_dim, config.num_heads, config.dropout)
        self.feed_forward_norm = nn.LayerNorm(config.embed_dim, eps=1e-5)
        self.feed_forward = FeedForward(config.embed_dim, config.mlp_ratio, config.dropout)

    def forward(self, tokens, return_attention=False):
        attention_output = self.attention(self.attention_norm(tokens), return_attention)
        if return_attention:
            attention_output, weights = attention_output
        tokens = tokens + attention_output
        tokens = tokens + self.feed_forward(self.feed_forward_norm(tokens))
        return (tokens, weights) if return_attention else tokens


class DoodleViT(nn.Module):
    def __init__(self, config: ModelConfig | None = None):
        super().__init__()
        self.config = config or ModelConfig()
        c = self.config
        number_of_tokens = (c.image_size // c.patch_size)**2 + 1
        self.patch_embedding = PatchEmbedding(c)
        self.class_token = nn.Parameter(torch.empty(1, 1, c.embed_dim))
        self.position_embedding = nn.Parameter(torch.empty(1, number_of_tokens, c.embed_dim))
        self.embedding_dropout = nn.Dropout(c.dropout)
        self.blocks = nn.ModuleList([TransformerBlock(c) for _ in range(c.depth)])
        self.final_norm = nn.LayerNorm(c.embed_dim, eps=1e-5)
        self.classifier = nn.Linear(c.embed_dim, c.num_classes)
        self.apply(self.initialize_layer)
        nn.init.trunc_normal_(self.class_token, std=0.02)
        nn.init.trunc_normal_(self.position_embedding, std=0.02)

    @staticmethod
    def initialize_layer(layer):
        if isinstance(layer, nn.Linear):
            nn.init.trunc_normal_(layer.weight, std=0.02)
            nn.init.zeros_(layer.bias)
        elif isinstance(layer, nn.LayerNorm):
            nn.init.ones_(layer.weight)
            nn.init.zeros_(layer.bias)

    def embed(self, images):
        expected = (self.config.channels, self.config.image_size, self.config.image_size)
        if images.ndim != 4 or tuple(images.shape[1:]) != expected:
            raise ValueError(f"expected images [B,{','.join(map(str, expected))}]")
        patches = self.patch_embedding(images)
        class_tokens = self.class_token.expand(images.shape[0], -1, -1)
        tokens = torch.cat((class_tokens, patches), dim=1)
        return self.embedding_dropout(tokens + self.position_embedding)

    def forward(self, images, return_attention=False):
        tokens = self.embed(images)
        attention_maps = []
        for block in self.blocks:
            if return_attention:
                tokens, weights = block(tokens, return_attention=True)
                attention_maps.append(weights)
            else:
                tokens = block(tokens)
        class_representation = self.final_norm(tokens)[:, 0]
        logits = self.classifier(class_representation)
        return (logits, attention_maps) if return_attention else logits


class LinearBaseline(nn.Module):
    """7,850 parameters at the default geometry; learns no attention."""
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.classifier = nn.Linear(config.channels * config.image_size**2, config.num_classes)

    def forward(self, images):
        return self.classifier(images.flatten(1))


def build_model(kind, config):
    if kind == "vit":
        return DoodleViT(config)
    if kind == "linear":
        return LinearBaseline(config)
    raise ValueError(f"unknown model kind: {kind}")


def parameter_count(model):
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
