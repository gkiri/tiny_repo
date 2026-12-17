"""Stage 1 in code: the projector learns to speak to a frozen LLM (V17 and V18).

Only the projector and four small helper heads learn. The vision encoder never
runs in stage 1: each picture's 64 patch tokens are read from a cache. The LLM
is frozen, and it reads two routes for every row:

  - the teacher route: the scene's settings as words,
    "[light dim | cat staring] is the lamp on?";
  - the student route: the same question, with the image's 16 image tokens in
    place of those words.

Both routes are given the same reply. The loss matches the student's next-token
probabilities to the teacher's (the KL divergence, knowledge distillation), adds
the cross-entropy of the reply's own tokens, and adds the helper heads' losses.
Each line of the run's training code is here, under the course's names
(train_stage1.py 122-331 in the source).
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from training.tiny_vlm.llm import LLM, LLMConfig
from training.tiny_vlm.model import chat_prompt
from training.tiny_vlm.projector import Projector

LIGHT = ["dark", "dim", "soft", "bright", "direct"]
NIGHT = ["day", "night"]
WEATHER = ["clear", "cloudy", "rain", "snow", "storm"]
OBJECTS = ["jade", "watering_can", "cake", "ball", "cat", "bird"]
NO_LABEL = -100  # the label of a head that the picture cannot show
# the loss's weights: cross-entropy, the scene heads, the objects
W_CE, W_AUX, W_OBJ = 0.5, 0.1, 0.3
MAX_LEN = 100  # every prompt and reply together stays within 100 positions
CONTEXT = 128                         # the LLM's context window


def freeze(module: nn.Module) -> nn.Module:
    """Lock a module. eval() turns dropout off; requires_grad_(False) stores no
    gradient for its numbers."""
    module.eval()
    for p in module.parameters():
        p.requires_grad_(False)
    return module


class HelperHeads(nn.Module):
    """Four small linear heads on the image tokens. They name what the picture shows,
    and they are removed after stage 1: the stage-2 file holds none of them. 41,490
    numbers."""

    def __init__(self, d_model: int = 384, image_tokens: int = 16):
        super().__init__()
        self.light = nn.Linear(d_model, len(LIGHT))                        # 1,925
        self.night = nn.Linear(d_model, len(NIGHT))                        # 770
        self.weather = nn.Linear(d_model, len(WEATHER))                    # 1,925
        self.objects = nn.Linear(image_tokens * d_model, len(OBJECTS))     # 36,870

    def forward(self, image_tokens: torch.Tensor) -> dict[str, torch.Tensor]:
        """Image vectors [B, 18, 384] -> the logits of each head. The scene heads read
        the mean of the 16 image tokens; the objects head reads all 16, laid end to
        end."""
        pooled = image_tokens[:, 1:-1].mean(1)
        return {"light": self.light(pooled), "night": self.night(pooled),
                "weather": self.weather(pooled),
                "objects": self.objects(image_tokens[:, 1:-1].flatten(1))}


def gather(logits: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    """The logits at each row's reply positions: [B, T, 4096] at pos [B, R] -> [B, R,
    4096]."""
    return logits[torch.arange(logits.shape[0]).unsqueeze(1), pos]


@torch.no_grad()
def teacher_log_probs(llm: LLM, batch: dict) -> torch.Tensor:
    """The teacher's log-probabilities at the reply positions. No graph is built:
    nothing before it learns."""
    return F.log_softmax(gather(llm(batch["teacher_ids"]), batch["teacher_pos"]), -1)


def reply_losses(
    vlm, batch: dict, image_tokens: torch.Tensor, teacher_logp: torch.Tensor
):
    """The KL term and the cross-entropy, each a mean over the reply tokens of every
    row (masked: padding is left out)."""
    logits = vlm.llm(inputs_embeds=vlm.embed(batch["student_ids"], image_tokens))
    student_logp = F.log_softmax(gather(logits, batch["student_pos"]), -1)
    mask = batch["mask"].float()
    # per reply token, over 4,096 tokens
    kl = (teacher_logp.exp() * (teacher_logp - student_logp)).sum(-1)
    ce = -student_logp.gather(-1, batch["reply"].unsqueeze(-1)).squeeze(-1)
    return (kl * mask).sum() / mask.sum(), (ce * mask).sum() / mask.sum()


def helper_losses(heads: HelperHeads, image_tokens: torch.Tensor, batch: dict):
    """The scene heads' cross-entropy (each head that has a label in the batch,
    averaged) and the objects' binary cross-entropy over the labelled entries. A
    head with no label adds nothing, and keeps a gradient path."""
    logits = heads(image_tokens)
    scene = [F.cross_entropy(logits[h], batch[h], ignore_index=NO_LABEL)
             for h in ("light", "night", "weather") if (batch[h] != NO_LABEL).any()]
    aux = sum(scene) / len(scene) if scene else logits["light"].sum() * 0
    labelled = batch["objects"] >= 0
    if labelled.any():
        obj = F.binary_cross_entropy_with_logits(
            logits["objects"][labelled], batch["objects"][labelled]
        )
    else:
        obj = logits["objects"].sum() * 0
    return aux, obj


def stage1_loss(kl, ce, aux, obj) -> dict:
    """The total the run minimises: 1 x KL + 0.5 x cross-entropy + 0.1 x scene heads +
    0.3 x objects."""
    total = kl + W_CE * ce + W_AUX * aux + W_OBJ * obj
    return {"kl": kl, "ce": ce, "aux": aux, "obj": obj, "total": total}


def make_optimizer(
    projector: Projector,
    heads: HelperHeads,
    lr: float = 1e-3,
    weight_decay: float = 0.01,
):
    """AdamW over the projector's trainable numbers and the heads' (585,746 numbers).
    The LLM is not in the list."""
    params = [p for p in projector.parameters() if p.requires_grad]
    params += list(heads.parameters())
    return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)


def lr_lambda(steps: int):
    """The rate's multiplier at step s: a linear warm-up over max(1, int(0.03 x steps))
    steps, then a cosine to a tenth."""
    warm = max(1, int(0.03 * steps))
    def multiplier(s: int) -> float:
        if s < warm:
            return (s + 1) / warm
        angle = math.pi * (s - warm) / max(1, steps - warm)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(angle))

    return multiplier


def train_step(
    vlm, heads: HelperHeads, optimizer, scheduler, batch: dict, grids: torch.Tensor
) -> dict:
    """One step: the forward pass on the batch's cached grids, then the update. Returns
    the terms and the length of the gradients before the clip (train_stage1.py
    318-331)."""
    vlm.projector.train()
    heads.train()
    teacher_logp = teacher_log_probs(vlm.llm, batch)
    image_tokens = vlm.projector(grids)
    kl, ce = reply_losses(vlm, batch, image_tokens, teacher_logp)
    aux, obj = helper_losses(heads, image_tokens, batch)
    terms = stage1_loss(kl, ce, aux, obj)
    optimizer.zero_grad(set_to_none=True)
    terms["total"].backward()
    params = [p for group in optimizer.param_groups for p in group["params"]]
    grad_norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
    optimizer.step()
    scheduler.step()
    out = {k: float(v.detach()) for k, v in terms.items()}
    return {**out, "grad_norm": float(grad_norm)}


def count_gradients(modules: dict) -> dict:
    """Per module, the numbers that got a non-zero gradient at the last backward()."""
    counts = {}
    for name, m in modules.items():
        grads = [p for p in m.parameters() if p.grad is not None]
        counts[name] = sum(p.numel() for p in grads if bool(p.grad.abs().sum() > 0))
    return counts


def encode_row(row: dict, tokenizer) -> dict | None:
    """A stage-1 row as token ids: the teacher's words (no image), the student's (the
    image's places) and the reply with its end token. None when a route would be
    longer than the run allows (train_stage1.py 122-127)."""
    teacher = tokenizer.encode(chat_prompt(row["teacher_user"], image=False)).ids
    student = tokenizer.encode(chat_prompt(row["student_user"])).ids
    reply = tokenizer.encode(row["reply"] + "<|im_end|>").ids
    if (len(student) + len(reply) - 1 > MAX_LEN
            or len(teacher) + len(reply) - 1 > CONTEXT):
        return None
    return {**row, "teacher": teacher, "student": student, "reply": reply}


def collate(items: list[dict]) -> dict:
    """Pad encoded rows into one batch (train_stage1.py 135-149). Each route's sequence
    is its prompt and the reply without its last token; each reply token is read at
    the position before it."""
    B = len(items)
    R = max(len(it["reply"]) for it in items)
    S = max(len(it["student"]) + len(it["reply"]) - 1 for it in items)
    T = max(len(it["teacher"]) + len(it["reply"]) - 1 for it in items)
    student_ids = torch.zeros(B, S, dtype=torch.long)
    teacher_ids = torch.zeros(B, T, dtype=torch.long)
    student_pos = torch.zeros(B, R, dtype=torch.long)
    teacher_pos = torch.zeros(B, R, dtype=torch.long)
    reply = torch.zeros(B, R, dtype=torch.long)
    mask = torch.zeros(B, R, dtype=torch.bool)
    for b, it in enumerate(items):
        n = len(it["reply"])
        routes = ((student_ids, student_pos, it["student"]),
                  (teacher_ids, teacher_pos, it["teacher"]))
        for ids, pos, prompt in routes:
            seq = prompt + it["reply"][:-1]
            ids[b, :len(seq)] = torch.tensor(seq)
            pos[b, :n] = torch.arange(len(prompt) - 1, len(prompt) - 1 + n)
        reply[b, :n] = torch.tensor(it["reply"])
        mask[b, :n] = True
    batch = {"student_ids": student_ids, "teacher_ids": teacher_ids,
             "student_pos": student_pos, "teacher_pos": teacher_pos,
             "reply": reply, "mask": mask,
             "objects": torch.tensor([it["objects"] for it in items],
                                     dtype=torch.float)}
    for h in ("light", "night", "weather"):
        batch[h] = torch.tensor([it["aux"][h] for it in items])
    batch["images"] = [it["img"] for it in items]
    return batch


def target_rms(llm: LLM) -> float:
    """The RMS of the LLM's token embedding table: the size the image tokens are
    matched to at the start (line 291)."""
    return llm.token_embedding.weight.pow(2).mean().sqrt().item()


def build_phyll_init(llm: LLM) -> None:
    """Re-draw every Linear and Embedding at normal(0, .02), in the module order of
    Build Phyll's model. Its constructor draws each layer's default initialisation
    first, and this second pass draws again: the run's start depends on the draws,
    so the course's LLM must make the same ones before the projector is built."""
    for m in llm.modules():
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)


def run_start(
    sample_rms: float, target: float, seed: int = 0
) -> tuple[Projector, HelperHeads]:
    """The stage-1 run's start, reconstructed (V17 and V18: a reconstruction, labelled
    as one wherever it is shown).

    The random draws follow train_stage1.py's main(): the seed, then the LLM's
    construction and initialisation, then the projector's. The projector's scale is
    match_rms's last line, on the RMS of the run's 256 sampled pictures
    (`sample_rms`, pin/stage1/start.json). Then the four helper heads are drawn."""
    torch.manual_seed(seed)
    build_phyll_init(LLM(LLMConfig()))
    proj = Projector()
    proj.scale.fill_(target / sample_rms)
    return proj, HelperHeads()
