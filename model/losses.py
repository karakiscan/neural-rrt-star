"""Loss and metrics for path-mask prediction.

Path cells are ~2% of a map, so with plain BCE the model learns "no path
anywhere" and still scores 98% accuracy. Two fixes, used together:
  * weighted BCE: an error on a path cell costs pos_weight times more,
  * Dice loss: measures the overlap of prediction and path directly and does not
    care about the class imbalance.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


def soft_dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    """1 - Dice, computed per sample and averaged over the batch."""
    prob = torch.sigmoid(logits.float())
    target = target.float()
    dims = tuple(range(1, prob.ndim))
    inter = (prob * target).sum(dims)
    total = prob.sum(dims) + target.sum(dims)
    return 1 - ((2 * inter + eps) / (total + eps)).mean()


class BCEDiceLoss(nn.Module):
    def __init__(self, pos_weight: float = 1.0, dice_weight: float = 1.0) -> None:
        super().__init__()
        self.register_buffer("pos_weight", torch.tensor(float(pos_weight)))
        self.dice_weight = dice_weight

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits.float(), target.float(),
                                                 pos_weight=self.pos_weight)
        return bce + self.dice_weight * soft_dice_loss(logits, target)


def pos_weight_from_targets(target: torch.Tensor) -> float:
    """sqrt(negatives / positives). The full ratio (~50) pushes the model to very
    wide predictions; the square root is a common middle ground."""
    pos = float(target.float().sum())
    return math.sqrt((target.numel() - pos) / max(pos, 1.0))


@torch.no_grad()
def confusion_counts(logits: torch.Tensor, target: torch.Tensor,
                     threshold: float = 0.5) -> tuple[int, int, int]:
    """(TP, FP, FN) cell counts at the given probability threshold."""
    pred = torch.sigmoid(logits.float()) > threshold
    truth = target > 0.5
    return int((pred & truth).sum()), int((pred & ~truth).sum()), int((~pred & truth).sum())
