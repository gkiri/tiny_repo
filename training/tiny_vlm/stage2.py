"""Stage 2 in code: the model learns to answer questions about images (V19, V20).

Stage 2 trains the projector, the LLM's blocks and the token and position
embeddings, each at its own learning rate. The vision encoder stays locked. The
loss has two terms:

  - the masked cross-entropy: each target counts only where the mask is on, the
    answer and the end of its turn. The image's places, the chat template and
    the user's words are never scored;
  - the replay term: on the text-only replay examples, the KL divergence from a
    frozen copy of the base LLM (the teacher). It keeps the text path from
    forgetting what the base LLM already knows (catastrophic forgetting).

Each function here is one part of the run's code (train_stage2.py in the
source; the line numbers are in each docstring).
"""
from __future__ import annotations

import math
import random

import torch
import torch.nn.functional as F
from torch import nn

from training.tiny_vlm.llm import LLM
from training.tiny_vlm.model import IM_END_ID, MAX_LEN, TinyVLM, chat_prompt

ANSWER_CUE = [1, 347, 262]        # <|im_start|> assistant \n, the cue before a reply
TEXT_CAP = 128                    # the most positions a text example may take
KL_WEIGHT = 1.0                   # the replay term's weight in the loss
FORGET_MAX = 0.07                 # nats per answer token: the forgetting limit
UNREADABLE_MAX = 0.03             # the share of answers a judge cannot read


def answer_mask(ids: list[int]) -> list[bool]:
    """True on each reply's tokens and on the <|im_end|> that closes the reply.

    A reply starts after the cue (train_stage2.py 66-76)."""
    mask, inside = [False] * len(ids), False
    for i in range(len(ids)):
        if inside:
            mask[i] = True
            if ids[i] == IM_END_ID:
                inside = False
        elif i >= 2 and ids[i - 2:i + 1] == ANSWER_CUE:
            inside = True
    return mask


def encode_example(example: dict, tok) -> list[tuple[list[int], list[bool]]]:
    """One (ids, mask) pair per reply (train_stage2.py 83-104).

    A picture example is the prompt, with the image's 18 places, and each reply
    with <|im_end|>: the mask is False on the prompt and True on the reply. A text
    example is its chat text, masked by answer_mask. Over its cap, an example
    raises ValueError: the source stops the run there (105-106)."""
    if example.get("img") is not None:
        prompt = tok.encode(chat_prompt(example["user"])).ids
        replies = example.get("replies") or [example["reply"]]
        variants = []
        for reply in replies:
            reply_ids = tok.encode(reply + "<|im_end|>").ids
            variants.append((prompt + reply_ids,
                             [False] * len(prompt) + [True] * len(reply_ids)))
        if any(len(ids) - 1 > MAX_LEN for ids, _ in variants):
            raise ValueError(f"picture example over {MAX_LEN} positions")
        return variants
    if example.get("replies"):
        texts = [chat_prompt(example["user"], image=False) + r + "<|im_end|>"
                 for r in example["replies"]]
    else:
        texts = [example["text"]]
    variants = []
    for text in texts:
        ids = tok.encode(text).ids
        variants.append((ids, answer_mask(ids)))
    if any(len(ids) - 1 > TEXT_CAP for ids, _ in variants):
        raise ValueError(f"text example over {TEXT_CAP} positions")
    return variants


def collate(examples: list[dict], patch_tokens: torch.Tensor,
            epoch: int = 0) -> dict:
    """A batch (train_stage2.py 112-129). Each example is read in its reply
    epoch % K. The inputs are ids[:-1], the targets ids[1:], and the mask is
    shifted the same way, so each target keeps its own flag. Rows are padded
    with 0 and False. patch_tokens [B, 64, 256] are the locked encoder's output
    for each picture, zeros for a text example."""
    picks = [ex["variants"][epoch % len(ex["variants"])] for ex in examples]
    T = max(len(ids) - 1 for ids, _ in picks)
    x = torch.zeros(len(picks), T, dtype=torch.long)
    y = torch.zeros(len(picks), T, dtype=torch.long)
    mask = torch.zeros(len(picks), T, dtype=torch.bool)
    for b, (ids, on) in enumerate(picks):
        n = len(ids) - 1
        x[b, :n] = torch.tensor(ids[:-1])
        y[b, :n] = torch.tensor(ids[1:])
        mask[b, :n] = torch.tensor(on[1:])
    return {"x": x, "y": y, "mask": mask, "patch_tokens": patch_tokens,
            "has_image": torch.tensor([ex.get("img") is not None
                                       for ex in examples]),
            "replay": torch.tensor([ex.get("src") == "replay"
                                    for ex in examples])}


def freeze(module: nn.Module) -> nn.Module:
    """Lock a module: no gradient is kept for its numbers, and eval() turns
    dropout off. The encoder and the teacher are locked this way (365-367)."""
    for p in module.parameters():
        p.requires_grad_(False)
    return module.eval()


def param_groups(model: TinyVLM, lr_projector: float = 1e-3,
                 lr_llm: float = 1e-4, embedding_factor: float = 0.3) -> list[dict]:
    """Three groups, three rates (train_stage2.py 379-384): the projector; the
    LLM's blocks and final LayerNorm; the token and position embeddings, at 0.3
    times the LLM's rate. The embeddings are found by identity, so the tied output
    layer (the token table's own tensor) is in their group once."""
    llm = model.llm
    embeddings = [llm.token_embedding.weight, llm.position_embedding.weight]
    skip = {id(p) for p in embeddings}
    return [
        {"params": list(model.projector.parameters()), "lr": lr_projector},
        {"params": [p for p in llm.parameters() if id(p) not in skip],
         "lr": lr_llm},
        {"params": embeddings, "lr": embedding_factor * lr_llm},
    ]


def stage2_loss(model: TinyVLM, teacher: LLM,
                batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """The two terms (train_stage2.py 132-145, 440-441).

    ce: the masked cross-entropy, summed over the mask and divided by its count.
    kl: the replay term. On the replay examples only, KL(teacher || model) per
    answer target, the teacher read under no_grad. It is 0 when the batch holds
    no replay example."""
    image_tokens = model.projector(batch["patch_tokens"])
    logits = model.llm(inputs_embeds=model.embed(
        batch["x"], image_tokens, batch["has_image"]))
    logp = F.log_softmax(logits, -1)
    mask = batch["mask"].float()
    picked = logp.gather(-1, batch["y"].unsqueeze(-1)).squeeze(-1)
    ce = -(picked * mask).sum() / mask.sum()
    kl = logp.new_zeros(())
    replay = batch["replay"]
    if replay.any():
        with torch.no_grad():
            teacher_logp = F.log_softmax(teacher(batch["x"][replay]), -1)
        kl_tok = (teacher_logp.exp() * (teacher_logp - logp[replay])).sum(-1)
        kl = (kl_tok * mask[replay]).sum() / mask[replay].sum()
    return ce, kl


def lr_lambda(step: int, steps: int, warm_frac: float = 0.03,
              floor: float = 0.1) -> float:
    """The multiplier of every rate at step s (train_stage2.py 385-388): a
    linear warm-up over max(1, int(warm_frac x steps)) steps, then a cosine
    down to floor times the rate."""
    warm = max(1, int(warm_frac * steps))
    if step < warm:
        return (step + 1) / warm
    cosine = 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, steps - warm)))
    return floor + (1 - floor) * cosine


def train_step(model: TinyVLM, teacher: LLM, optimiser, scheduler,
               batch: dict) -> dict[str, float]:
    """One update (train_stage2.py 437-446). Train mode, so dropout is on. The
    gradients are scaled down to length 1 when they are longer. Returns the
    three losses and the gradients' length before that clip."""
    model.train()
    ce, kl = stage2_loss(model, teacher, batch)
    loss = ce + KL_WEIGHT * kl
    optimiser.zero_grad(set_to_none=True)
    loss.backward()
    trainable = [p for group in optimiser.param_groups for p in group["params"]]
    length = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
    optimiser.step()
    scheduler.step()
    return {"ce": ce.item(), "kl": kl.item(), "loss": loss.item(),
            "grad_norm": float(length)}


def choose_checkpoint(history: list[dict]) -> int:
    """The step whose weights the run keeps (train_stage2.py 414-419, 426-427).

    Only the evaluations that are eligible count: forgetting at most FORGET_MAX,
    unreadable answers at most UNREADABLE_MAX, and no expected cell left without
    questions. Among them, the most passing cells wins. The mean of the cells'
    accuracy-to-target ratios (each capped at 1) breaks a tie."""
    eligible = [h for h in history
                if h["forgetting_nats"] <= FORGET_MAX
                and h["unreadable"] <= UNREADABLE_MAX
                and not h["coverage_empty"]]
    return max(eligible, key=lambda h: (h["passing"], h["mean"]))["step"]


def run_order(examples: list[dict], seed: int = 0) -> list[dict]:
    """The training examples in the run's epoch-0 order (train_stage2.py 336,
    355-356, 435). First the sorted held-out pictures are shuffled; then the
    training examples. The --init run draws no match_rms sample (369-373). The
    goldens use this; a notebook shuffles its own small set."""
    rng = random.Random(seed)
    pictures = sorted({ex["img"] for ex in examples
                       if ex["split"] == "eval" and ex.get("img")})
    rng.shuffle(pictures)
    train = [ex for ex in examples if ex["split"] == "train"]
    rng.shuffle(train)
    return train
