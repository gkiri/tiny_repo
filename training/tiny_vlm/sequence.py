"""The training sequence: one example's ids and loss mask, and a batch of them (Tiny VLM
V15).

The rules are the source's (train_stage2.py 66-76, 89-93, 112-129, 137 and 440), in
this course's names. A picture row's ids are the template's ids around the image's
places; the loss mask is on the assistant's answer and the end mark that closes it. The
batch shifts the ids by one place: the input is ids[:-1], the target is ids[1:].
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .model import IM_END_ID, IM_START_ID, PAD_ID, chat_prompt

ANSWER_CUE_IDS = [
    IM_START_ID,
    347,
    262,
]  # <|im_start|> assistant and a new line; the tests check the tokenizer


def loss_mask(ids: list[int]) -> list[bool]:
    """True on every assistant turn's answer tokens and the end mark that closes each;
    False elsewhere.
    """
    mask, inside = [False] * len(ids), False
    for i, token in enumerate(ids):
        if inside:
            mask[i] = True
            inside = token != IM_END_ID
        elif ids[max(0, i - 2) : i + 1] == ANSWER_CUE_IDS:
            inside = True
    return mask


def encode_example(row: dict, tokenizer, epoch: int = 0) -> dict:
    """One stored row to {"ids", "mask", "image"}. A row with replies uses replies[epoch
    % len(replies)].
    """
    replies = row.get('replies') or ([row['reply']] if 'reply' in row else None)
    if replies is None:  # a replay row: its stored chat text, as it is
        text = row['text']
    else:
        reply = replies[epoch % len(replies)]
        text = (
            chat_prompt(row['user'], image=row['img'] is not None)
            + reply
            + '<|im_end|>'
        )
    ids = tokenizer.encode(text).ids
    return {'ids': ids, 'mask': loss_mask(ids), 'image': row['img']}


def collate(examples: list[dict], pixels=None) -> dict:
    """Examples of ids, mask and image to a batch: inputs, targets and loss_mask [B, T]
    (right-padded), has_image [B] and images [B, 3, 256, 256] (zeros for a text-only
    row), or None when no row has an image. T is the longest example's length less one.
    pixels(key) returns one image's [3, 256, 256] tensor.
    """
    B = len(examples)
    T = max(len(e['ids']) for e in examples) - 1
    inputs = torch.full((B, T), PAD_ID, dtype=torch.long)
    targets = torch.full((B, T), PAD_ID, dtype=torch.long)
    mask = torch.zeros(B, T, dtype=torch.bool)
    for b, e in enumerate(examples):
        n = len(e['ids']) - 1
        inputs[b, :n] = torch.tensor(e['ids'][:-1])
        targets[b, :n] = torch.tensor(e['ids'][1:])
        mask[b, :n] = torch.tensor(e['mask'][1:])
    has_image = torch.tensor([e['image'] is not None for e in examples])
    images = None
    if has_image.any():
        if pixels is None:
            raise ValueError('a row has an image: pass pixels(key) to collate')
        images = torch.zeros(B, 3, 256, 256)
        for b, e in enumerate(examples):
            if e['image'] is not None:
                images[b] = pixels(e['image'])
    return {
        'inputs': inputs,
        'targets': targets,
        'loss_mask': mask,
        'has_image': has_image,
        'images': images,
    }


def masked_cross_entropy(logits, targets, loss_mask) -> torch.Tensor:
    """The mean of -ln p(target) over the counted targets: the sum over the mask divided
    by the mask's count.
    """
    logp = F.log_softmax(logits, dim=-1)
    nll = -logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return (nll * loss_mask).sum() / loss_mask.sum()
