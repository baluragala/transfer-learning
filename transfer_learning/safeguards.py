"""
safeguards.py — the practical guardrails that make fine-tuning survivable.
==========================================================================

WHY
---
The agenda asks for "trade-offs, risks, and practical safeguards" around full
fine-tuning. This module is that list, made executable. Unfreezing a backbone
takes one line; unfreezing it *without destroying it* is a set of specific,
boring, individually unimpressive techniques. Together they are the difference
between fine-tuning that works and fine-tuning that produces a model worse than
the frozen baseline you started from.

Each safeguard here exists because of a specific failure:

| Safeguard | The failure it prevents |
|---|---|
| Discriminative LRs (`freezing.param_groups`) | head-sized gradients wrecking the backbone |
| **LR warmup** | the very first steps — largest, least informed — hitting at full LR |
| **Layer-wise LR decay** | disturbing early layers whose features are the most general |
| **Gradual unfreezing** (`freezing.GradualUnfreezer`) | exposing the backbone before the head has settled |
| **Early stopping** | overfitting a small dataset once capacity is unlocked |
| **Best-checkpoint restore** | shipping the last epoch when epoch 3 was the good one |
| **Gradient clipping** | a single bad batch producing an enormous update |
| **Label smoothing** | overconfidence on a small, noisy training set |

One item is deliberately **not** on that list: freezing BatchNorm statistics. It
is a *decision*, not a safeguard — measured on both datasets in this package, it
helps on a far domain and is roughly neutral-to-harmful on a near one. Treat it
as a knob you set explicitly and record, not a precaution you always take.

WHAT / HOW
----------
Everything is a small, independently usable object so a notebook can turn exactly
one safeguard on and measure what it changed. That is the point: safeguards are
taught by removing them and watching the damage, not by listing them on a slide.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Warmup + schedule
# ---------------------------------------------------------------------------
class WarmupScheduler:
    """
    Linearly ramp the learning rate from ~0 to its configured value over the first
    `warmup_epochs`, then optionally hand over to cosine decay.

    Why the first steps specifically? At step 0 the head is random, so the loss is
    at its maximum and the gradient is at its largest — and it is also at its
    *least informative*, because it is mostly a signal about the random head, not
    about the task. Applying the full learning rate to a pre-trained backbone at
    that exact moment is the worst possible timing. Warmup delays the backbone's
    exposure to large updates until the gradients mean something.

    Operates on the per-group LRs set up by `freezing.param_groups`, so the
    head/backbone ratio is preserved throughout — warmup scales every group, it
    does not flatten them.
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_epochs: int = 1,
        total_epochs: int = 10,
        mode: Optional[str] = "cosine",
        min_lr_factor: float = 0.01,
    ):
        self.optimizer = optimizer
        self.warmup_epochs = max(0, warmup_epochs)
        self.total_epochs = max(1, total_epochs)
        self.mode = mode
        self.min_lr_factor = min_lr_factor
        self.base_lrs = [g["lr"] for g in optimizer.param_groups]

    def _factor(self, epoch: int) -> float:
        if self.warmup_epochs and epoch < self.warmup_epochs:
            # +1 so epoch 0 gets a non-zero (but small) rate rather than exactly 0
            return (epoch + 1) / (self.warmup_epochs + 1)
        if self.mode == "cosine":
            progress = (epoch - self.warmup_epochs) / max(1, self.total_epochs - self.warmup_epochs)
            progress = min(1.0, max(0.0, progress))
            return self.min_lr_factor + (1 - self.min_lr_factor) * 0.5 * (1 + math.cos(math.pi * progress))
        if self.mode == "step":
            return 0.1 ** (epoch // max(1, self.total_epochs // 3))
        return 1.0

    def step(self, epoch: int) -> List[float]:
        """Set LRs for `epoch`. Call at the START of the epoch, not the end."""
        factor = self._factor(epoch)
        lrs = []
        for group, base in zip(self.optimizer.param_groups, self.base_lrs):
            group["lr"] = base * factor
            lrs.append(group["lr"])
        return lrs

    def current_lrs(self) -> List[float]:
        return [g["lr"] for g in self.optimizer.param_groups]


# ---------------------------------------------------------------------------
# Early stopping + best-checkpoint restore
# ---------------------------------------------------------------------------
@dataclass
class EarlyStopping:
    """
    Stop when validation accuracy has not improved for `patience` epochs, and
    remember the best weights seen.

    Unfreezing a backbone multiplies trainable capacity by ~100x while the dataset
    stays the same size. On 244 images, a fully unfrozen ResNet-18 can reach 100%
    training accuracy in a handful of epochs while validation accuracy is already
    falling. Early stopping is what converts "we trained for 20 epochs" from a
    liability into a non-event.

    `restore_best` matters as much as the stopping itself: without it you keep the
    *last* weights, which are by definition the most overfit ones you produced.
    """

    patience: int = 3
    min_delta: float = 0.0
    restore_best: bool = True
    mode: str = "max"  # "max" for accuracy, "min" for loss

    best_score: Optional[float] = None
    best_epoch: int = -1
    best_state: Optional[Dict[str, torch.Tensor]] = field(default=None, repr=False)
    epochs_without_improvement: int = 0
    stopped_epoch: Optional[int] = None

    def _improved(self, score: float) -> bool:
        if self.best_score is None:
            return True
        if self.mode == "max":
            return score > self.best_score + self.min_delta
        return score < self.best_score - self.min_delta

    def step(self, score: float, epoch: int, model: Optional[nn.Module] = None) -> bool:
        """Record an epoch's score. Returns True if training should stop."""
        if self._improved(score):
            self.best_score = score
            self.best_epoch = epoch
            self.epochs_without_improvement = 0
            if self.restore_best and model is not None:
                self.best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            self.epochs_without_improvement += 1
            if self.epochs_without_improvement >= self.patience:
                self.stopped_epoch = epoch
                return True
        return False

    def restore(self, model: nn.Module) -> bool:
        """Load the best weights back into `model`. True if anything was restored."""
        if self.best_state is None:
            return False
        model.load_state_dict(self.best_state)
        return True


# ---------------------------------------------------------------------------
# Gradient clipping
# ---------------------------------------------------------------------------
def clip_gradients(model: nn.Module, max_norm: float = 1.0) -> float:
    """
    Rescale gradients whose global norm exceeds `max_norm`; returns the norm
    *before* clipping.

    That returned value is the interesting part for teaching. Log it and you can
    watch the gradient norm spike in the first steps of a naive full fine-tune —
    the mechanism of catastrophic forgetting, visible as a number, before you ever
    see it in the accuracy curve. `train.py` records it every epoch for exactly
    this reason.
    """
    total = torch.nn.utils.clip_grad_norm_(
        [p for p in model.parameters() if p.requires_grad and p.grad is not None], max_norm
    )
    return float(total)


def grad_norm(model: nn.Module) -> float:
    """Global gradient L2 norm without modifying anything."""
    sq = 0.0
    for p in model.parameters():
        if p.requires_grad and p.grad is not None:
            sq += float(p.grad.detach().norm(2) ** 2)
    return math.sqrt(sq)


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------
def build_criterion(label_smoothing: float = 0.0) -> nn.Module:
    """
    Cross-entropy, optionally with label smoothing.

    Smoothing replaces the hard target (1.0 for the true class) with something
    like 0.9, spread over the rest. On a small fine-tuning set it discourages the
    model from driving its logits to extremes to fit a few hundred examples — a
    cheap, almost free regulariser that pairs well with unfreezing.
    """
    return nn.CrossEntropyLoss(label_smoothing=label_smoothing)


# ---------------------------------------------------------------------------
# Optimizer construction
# ---------------------------------------------------------------------------
def build_optimizer(
    param_groups: List[Dict],
    optimizer: str = "adamw",
    momentum: float = 0.9,
    weight_decay: float = 1e-4,
) -> torch.optim.Optimizer:
    """
    Build an optimizer over pre-built parameter groups (from
    `freezing.param_groups`), so per-group learning rates survive.

    AdamW is the default because it converges in few epochs, which is what a
    live session needs. SGD with momentum is offered because it is still the
    stronger choice for long fine-tuning runs and learners will meet it in the
    PyTorch tutorial.
    """
    opt = optimizer.lower()
    if opt == "adamw":
        return torch.optim.AdamW(param_groups, weight_decay=weight_decay)
    if opt == "adam":
        return torch.optim.Adam(param_groups, weight_decay=weight_decay)
    if opt == "sgd":
        return torch.optim.SGD(param_groups, momentum=momentum, weight_decay=weight_decay)
    raise ValueError(f"Unknown optimizer {optimizer!r}. Use adamw | adam | sgd.")


# ---------------------------------------------------------------------------
# The checklist — printed at the end of notebook 05.
# ---------------------------------------------------------------------------
SAFEGUARD_CHECKLIST = """
Before you unfreeze a backbone, confirm all six:

  1. Head trained first?          Train the head alone for 1-2 epochs, or use warmup.
  2. Backbone LR reduced?         10-100x below the head LR. Never the same value.
  3. BatchNorm decided?           Not "frozen" — DECIDED. Running stats update on
                                  forward passes regardless of requires_grad. Adapting
                                  them can help on a far domain and destabilise on small
                                  batches. Either way, choose it explicitly and record it.
  4. Validation split honest?     Untouched by augmentation, never trained on.
  5. Early stopping armed?        Plus restore-best, or you will ship the overfit epoch.
  6. Frozen baseline recorded?    You cannot claim fine-tuning helped without the
                                  number it has to beat.

If you cannot tick all six, partial retraining is the better default.
"""


def print_checklist() -> None:
    print(SAFEGUARD_CHECKLIST)
