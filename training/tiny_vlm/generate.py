"""Decoding: turning next-token probabilities into an answer, one token at a time.

At every step the model scores all 4,096 tokens for the next position. Special tokens the model must never write
(ids 3..63: the image tokens and the reserved ones) are ruled out. Then:

  - greedy decoding takes the most likely token (temperature 0);
  - sampling divides the logits by a temperature, keeps the top_k most likely tokens, then (min-p) only those whose
    probability is at least min_p times the most likely token's, and draws one from what is left.

The answer ends at <|im_end|>, or when prompt and answer reach MAX_LEN positions.
This is the slow, plain way: the whole sequence runs again for every new token (no KV cache).
"""
from __future__ import annotations

import torch

from .model import IM_END_ID, MAX_LEN, TinyVLM

NEVER = slice(3, 64)        # the ids no answer may contain


def filter_logits(logits: torch.Tensor, temperature: float, top_k: int = 50, min_p: float = 0.0) -> torch.Tensor:
    """[V] logits -> the logits a sampler may draw from (every other token at -inf)."""
    logits = logits / temperature
    kth = torch.topk(logits, min(top_k, logits.shape[-1])).values[-1]
    logits = logits.masked_fill(logits < kth, float("-inf"))                     # top-k
    if min_p > 0:
        p = logits.softmax(-1)
        logits = logits.masked_fill(p < min_p * p.max(), float("-inf"))          # min-p
    return logits


@torch.no_grad()
def generate(model: TinyVLM, ids: list[int], images: torch.Tensor | None = None, max_new: int = 40,
             temperature: float = 0.0, top_k: int = 50, min_p: float = 0.0,
             generator: torch.Generator | None = None) -> list[int]:
    """The answer's token ids (ending with <|im_end|> when the model ends its turn)."""
    model.eval()
    image_tokens = model.image_tokens(images) if images is not None else None
    answer: list[int] = []
    for _ in range(max_new):
        x = model.embed(torch.tensor([ids + answer]), image_tokens)
        logits = model.llm(inputs_embeds=x)[0, -1]
        logits[NEVER] = float("-inf")
        if temperature <= 0:
            nxt = int(logits.argmax())
        else:
            probs = filter_logits(logits, temperature, top_k, min_p).softmax(-1)
            nxt = int(torch.multinomial(probs, 1, generator=generator))
        answer.append(nxt)
        if nxt == IM_END_ID or len(ids) + len(answer) >= MAX_LEN:
            break
    return answer
