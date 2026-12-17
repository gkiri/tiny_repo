"""The LLM: a decoder-only transformer that predicts the next token. It was pre-trained from scratch on text alone
(the Build Phyll course) before it ever saw an image.

B = batch, T = positions (at most 128, the context window), C = d_model (384), H = heads (6), d = 64.

    token ids [B, T] -> token embeddings [B, T, 384]     (or `inputs_embeds`, with image tokens already spliced in)
      +  position embeddings [T, 384]                    one learned vector per position
      -> 6 decoder blocks: causal self-attention, then a feed-forward network (ReLU), each with a residual add
      -> LayerNorm -> lm_head -> logits [B, T, 4096]     one score per entry of the tokenizer's vocabulary

The lm_head shares its weights with the token embedding ("tied embeddings"). 8,726,016 parameters.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass(frozen=True)
class LLMConfig:
    vocab_size: int = 4096    # byte-level BPE tokenizer entries
    context: int = 128        # the context window: positions the model can read
    d_model: int = 384
    layers: int = 6
    heads: int = 6
    ffn: int = 768            # the feed-forward network's hidden width
    dropout: float = 0.1      # used only while training


def causal_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, dropout: nn.Dropout) -> torch.Tensor:
    """Scaled dot-product attention with a causal mask, [B, H, T, d] each: position t may attend only to positions
    0..t, so the model can never look at the token it is asked to predict."""
    T = q.shape[-2]
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])               # [B, H, T, T]
    causal = torch.ones(T, T, dtype=torch.bool, device=q.device).tril()
    scores = scores.masked_fill(~causal, float("-inf"))
    return dropout(scores.softmax(dim=-1)) @ v


class SelfAttention(nn.Module):
    def __init__(self, cfg: LLMConfig):
        super().__init__()
        self.heads = cfg.heads
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model)
        self.out = nn.Linear(cfg.d_model, cfg.d_model)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv(x).reshape(B, T, 3, self.heads, C // self.heads).permute(2, 0, 3, 1, 4)
        return self.out(causal_attention(q, k, v, self.dropout).transpose(1, 2).reshape(B, T, C))


class FeedForward(nn.Module):
    def __init__(self, cfg: LLMConfig):
        super().__init__()
        self.fc1 = nn.Linear(cfg.d_model, cfg.ffn)
        self.fc2 = nn.Linear(cfg.ffn, cfg.d_model)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.fc2(F.relu(self.fc1(x))))


class DecoderBlock(nn.Module):
    """A pre-LN transformer decoder block: x + causal attention(LayerNorm(x)), then x + FFN(LayerNorm(x))."""

    def __init__(self, cfg: LLMConfig):
        super().__init__()
        self.norm1 = nn.LayerNorm(cfg.d_model)
        self.attn = SelfAttention(cfg)
        self.norm2 = nn.LayerNorm(cfg.d_model)
        self.mlp = FeedForward(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class LLM(nn.Module):
    def __init__(self, cfg: LLMConfig = LLMConfig()):
        super().__init__()
        self.cfg = cfg
        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.position_embedding = nn.Embedding(cfg.context, cfg.d_model)
        self.dropout = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(DecoderBlock(cfg) for _ in range(cfg.layers))
        self.norm = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight           # tied embeddings: one matrix, used twice

    def forward(self, ids: torch.Tensor | None = None, inputs_embeds: torch.Tensor | None = None) -> torch.Tensor:
        """Token ids [B, T], or their embeddings [B, T, 384] (`inputs_embeds`) -> logits [B, T, 4096]."""
        x = self.token_embedding(ids) if inputs_embeds is None else inputs_embeds
        T = x.shape[1]
        assert T <= self.cfg.context, f"{T} positions; the context window is {self.cfg.context}"
        x = self.dropout(x + self.position_embedding(torch.arange(T, device=x.device)))
        for block in self.blocks:
            x = block(x)
        return self.lm_head(self.norm(x))
