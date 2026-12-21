"""pointing.py - the "where" token points at the named badge and the named tray (SPEC §6, "Pointing").

Before the trunk can drive anything it must find two things in the picture: the badge the sentence names and the
tray it names. We teach that directly. The "where" token (one learned token that reads the words and the patches)
scores each of the 144 patches twice, once for the badge and once for the tray. The loss is the cross-entropy on
the patch that holds the centre, plus an L1 on where the centre sits inside that patch.

Why a patch and an offset, not two numbers x and y: picking one of 144 patches is a classification the model can
learn from a few examples per patch, and the offset is a small correction that never has to cross a patch edge.
In the 6.4M tiny-vla project (R3, T11), pointing this way found the target on 98% of first frames where a plain
regression of x and y found 38%.

The trunk (model.py) calls PointingHead twice: after block 3 and after block 6. After block 3 the two softmax maps
are also added back to the patch tokens as learned marks (PatchMarks), so the later blocks, and the action expert
that reads them, see which patch was picked.

Conventions:
  - One world unit is one pixel; x runs right, y runs down; the 96 x 96 image is a 12 x 12 grid of 8 x 8 patches,
    numbered row by row: patch = (y // 8) * 12 + (x // 8).
  - A centre is a whole pixel (x, y). Its offset inside its patch is (x mod 8, y mod 8), a whole number 0..7,
    stored divided by 8, so in [0, 0.875]. The decoded point is 8 * column + 8 * offset (a float).
  - "Within 5 units" (SPEC §9 item 3) is |dx| <= 5 and |dy| <= 5, the magnet's pickup window (SPEC §1).
"""
import torch
from torch import nn
import torch.nn.functional as F

TARGETS = ("badge", "tray")  # the order of the two maps everywhere: 0 = the named badge, 1 = the named tray


def pointing_targets(xy, patch_size=8, grid=12):
    """Whole-pixel centres [..., 2] (x, y) -> (patch index [...] long, offset [..., 2] float in [0, 1)).

    Integer arithmetic first, so a centre on a patch edge goes to exactly one patch: x = 7 is the last pixel of
    column 0 (offset 7/8), x = 8 the first pixel of column 1 (offset 0).
    """
    xy = torch.as_tensor(xy).long()
    if (xy < 0).any() or (xy >= patch_size * grid).any():
        raise ValueError("a centre lies outside the picture")
    col, row = xy[..., 0] // patch_size, xy[..., 1] // patch_size
    offset = (xy - torch.stack([col, row], dim=-1) * patch_size).float() / patch_size
    return row * grid + col, offset


def decode_points(logits, offsets, patch_size=8, grid=12):
    """The most likely patch plus its offset -> points [B, 2 targets, 2] (x, y) in pixels, floats."""
    patch = logits.argmax(dim=-1)  # [B, 2]
    offset = offsets.gather(2, patch[..., None, None].expand(-1, -1, 1, 2))[:, :, 0]  # [B, 2, 2]
    corner = torch.stack([patch % grid, patch // grid], dim=-1).float() * patch_size
    return corner + offset * patch_size


class PointingHead(nn.Module):
    """The "where" token scores the patches: one query for the badge, one for the tray.

    logits[b, j, p] = <query_j(where), patch_p> / sqrt(D): a dot product, the same move attention makes, so the
    map is one attention row a learner can draw on the picture. Each patch also proposes an offset for each target
    (where the centre would sit if it were in this patch); only the offset at the true patch is trained.

    The inputs arrive already normalised by the trunk (model.py keeps one RMSNorm per pointing site).
    """

    def __init__(self, width):
        super().__init__()
        self.width = width
        self.queries = nn.Linear(width, len(TARGETS) * width)  # where -> one query per target
        self.offsets = nn.Linear(width, len(TARGETS) * 2)  # patch -> (dx, dy) inside the patch, per target

    def forward(self, patches, where):
        """patches: [B, 144, D]; where: [B, D] -> logits [B, 2, 144], offsets [B, 2, 144, 2] in patch units."""
        batch, n_patches, width = patches.shape
        queries = self.queries(where).reshape(batch, len(TARGETS), width)
        logits = queries @ patches.transpose(1, 2) / width ** 0.5
        offsets = self.offsets(patches).reshape(batch, n_patches, len(TARGETS), 2).transpose(1, 2)
        return logits, offsets


class PatchMarks(nn.Module):
    """Add the two maps back to the patches: patch_p += P(badge at p) * mark_badge + P(tray at p) * mark_tray.

    A sharp map puts nearly the whole mark on one patch; an unsure map spreads it thin. The marks are learned
    vectors, so the model chooses how a "this is the badge" patch should look to the blocks after it.
    """

    def __init__(self, width):
        super().__init__()
        self.marks = nn.Parameter(torch.randn(len(TARGETS), width) * 0.02)

    def forward(self, patches, logits):
        return patches + logits.float().softmax(dim=-1).to(patches.dtype).transpose(1, 2) @ self.marks.to(patches.dtype)


def pointing_loss(logits, offsets, badge_xy, tray_xy):
    """Cross-entropy on the patch holding each centre, plus L1 on the offset inside that patch.

    Returns (loss, parts): parts holds the four terms as detached tensors, for the loss curves.
    """
    patch_b, offset_b = pointing_targets(badge_xy)
    patch_t, offset_t = pointing_targets(tray_xy)
    patch = torch.stack([patch_b, patch_t], dim=1).to(logits.device)  # [B, 2]
    offset = torch.stack([offset_b, offset_t], dim=1).to(logits.device)  # [B, 2, 2]
    logits = logits.float()
    ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), patch.reshape(-1), reduction="none").view(patch.shape)
    picked = offsets.float().gather(2, patch[..., None, None].expand(-1, -1, 1, 2))[:, :, 0]  # [B, 2, 2]
    l1 = (picked - offset).abs().mean(dim=-1)  # [B, 2]
    loss = ce.mean() + l1.mean()
    parts = {"ce_badge": ce[:, 0].mean().detach(), "ce_tray": ce[:, 1].mean().detach(),  # tensors: read them
             "l1_badge": l1[:, 0].mean().detach(), "l1_tray": l1[:, 1].mean().detach()}   # only when logging
    return loss, parts


def pointing_hits(logits, offsets, badge_xy, tray_xy, tolerance=5):
    """Per scene and target, True if the decoded point is within `tolerance` on both axes: [B, 2] bool."""
    points = decode_points(logits.float(), offsets.float())
    truth = torch.stack([torch.as_tensor(badge_xy), torch.as_tensor(tray_xy)], dim=1).float().to(points.device)
    return ((points - truth).abs() <= tolerance).all(dim=-1)
