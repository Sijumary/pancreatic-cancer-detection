"""Segmentation evaluation metrics (NumPy) and combined Dice + Focal / CE losses (PyTorch)."""

from __future__ import annotations

from typing import Dict

import numpy as np


def compute_binary_segmentation_metrics(
    pred_prob: np.ndarray,
    target_mask: np.ndarray,
    threshold: float = 0.5,
    eps: float = 1e-7,
) -> Dict[str, float]:
    """Compute Dice, IoU (Jaccard), Sensitivity (Recall), and Specificity on binary masks.

    Handles empty-foreground slices gracefully (if both ground-truth and prediction are empty,
    Dice and IoU evaluate to 1.0).
    """
    pred_bin = (np.asarray(pred_prob) >= threshold).astype(np.float64).ravel()
    true_bin = (np.asarray(target_mask) > 0.5).astype(np.float64).ravel()

    tp = float(np.sum(pred_bin * true_bin))
    fp = float(np.sum(pred_bin * (1.0 - true_bin)))
    fn = float(np.sum((1.0 - pred_bin) * true_bin))
    tn = float(np.sum((1.0 - pred_bin) * (1.0 - true_bin)))

    if tp + fp + fn == 0.0:
        dice = 1.0
        iou = 1.0
    else:
        dice = (2.0 * tp + eps) / (2.0 * tp + fp + fn + eps)
        iou = (tp + eps) / (tp + fp + fn + eps)

    sensitivity = 1.0 if (tp + fn == 0.0) else (tp + eps) / (tp + fn + eps)
    specificity = 1.0 if (tn + fp == 0.0) else (tn + eps) / (tn + fp + eps)

    return {
        "dice": round(float(dice), 4),
        "iou": round(float(iou), 4),
        "sensitivity": round(float(sensitivity), 4),
        "specificity": round(float(specificity), 4),
    }


def build_segmentation_loss(multiclass: bool = False, dice_weight: float = 0.6, focal_weight: float = 0.4):
    """Build combined Dice + Focal (binary) or Dice + CrossEntropy (3-class) PyTorch loss."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    if not multiclass:

        class BinaryDiceFocalLoss(nn.Module):
            def __init__(self, d_w: float = dice_weight, f_w: float = focal_weight, gamma: float = 2.0):
                super().__init__()
                self.d_w = d_w
                self.f_w = f_w
                self.gamma = gamma

            def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
                targets = (targets > 0.5).float()
                probs = torch.sigmoid(logits)

                dims = (1, 2, 3)
                intersection = torch.sum(probs * targets, dim=dims)
                cardinality = torch.sum(probs + targets, dim=dims)
                dice_loss = 1.0 - ((2.0 * intersection + 1e-6) / (cardinality + 1e-6)).mean()

                bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
                p_t = probs * targets + (1.0 - probs) * (1.0 - targets)
                focal_loss = (((1.0 - p_t) ** self.gamma) * bce).mean()

                return self.d_w * dice_loss + self.f_w * focal_loss

        return BinaryDiceFocalLoss()

    class MultiClassDiceCELoss(nn.Module):
        def __init__(self, d_w: float = dice_weight, ce_w: float = focal_weight, num_classes: int = 3):
            super().__init__()
            self.d_w = d_w
            self.ce_w = ce_w
            self.num_classes = num_classes
            # Upweight pancreas (1) and especially tumor (2) relative to background (0)
            self.register_buffer("class_weights", torch.tensor([0.2, 1.0, 2.5], dtype=torch.float32))

        def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
            targets_long = targets.squeeze(1).long() if targets.ndim == 4 else targets.long()
            ce_loss = F.cross_entropy(logits, targets_long, weight=self.class_weights.to(logits.device))

            probs = F.softmax(logits, dim=1)
            one_hot = F.one_hot(targets_long, num_classes=self.num_classes).permute(0, 3, 1, 2).float()

            # Compute foreground Dice over pancreas & tumor channels (skip background channel 0)
            fg_probs = probs[:, 1:]
            fg_targets = one_hot[:, 1:]
            dims = (0, 2, 3)
            intersection = torch.sum(fg_probs * fg_targets, dim=dims)
            cardinality = torch.sum(fg_probs + fg_targets, dim=dims)
            dice_loss = 1.0 - ((2.0 * intersection + 1e-6) / (cardinality + 1e-6)).mean()

            return self.d_w * dice_loss + self.ce_w * ce_loss

    return MultiClassDiceCELoss()
