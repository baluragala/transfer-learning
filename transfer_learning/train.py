"""
train.py — the training loop, instrumented for teaching.
========================================================

WHY
---
An ordinary training loop reports loss and accuracy. That is not enough here,
because this session's claims are about *what happened inside the network*: did
the backbone drift, how large were the gradients when the random head first fired,
how much of the wall-clock cost came from updating parameters we did not need to
update. So this loop records those things as first-class outputs.

"What happens if you get this wrong?" If your loop only reports final accuracy,
catastrophic forgetting looks like "fine-tuning didn't help much" instead of
"the first 30 steps destroyed the features and the rest of training partially
rebuilt them". Same number, completely different diagnosis and fix.

WHAT
----
* `train_model()` — the loop. Handles warmup, gradual unfreezing (rebuilding the
  optimizer when the trainable set changes), BatchNorm re-freezing after every
  `model.train()`, early stopping, and best-weight restore.
* `History` — per-epoch record: losses, accuracies, learning rates, gradient
  norms, epoch times. Everything `viz.py` plots and everything
  `data/results/*.json` stores.

HOW
---
The loop is deliberately written out rather than delegated to a framework. The
whole session is about *which parameters move*, and a loop where you can see
`optimizer.step()` and the parameter groups it is stepping over is worth more
here than a tidier abstraction.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from . import config, freezing, safeguards
from .config import RunConfig


# ---------------------------------------------------------------------------
# History
# ---------------------------------------------------------------------------
@dataclass
class History:
    """Per-epoch record of a run. JSON-serialisable, so it lands in results files."""

    train_loss: List[float] = field(default_factory=list)
    train_acc: List[float] = field(default_factory=list)
    val_loss: List[float] = field(default_factory=list)
    val_acc: List[float] = field(default_factory=list)
    lrs: List[List[float]] = field(default_factory=list)
    grad_norms: List[float] = field(default_factory=list)
    epoch_times: List[float] = field(default_factory=list)
    trainable_at_epoch: List[List[str]] = field(default_factory=list)

    @property
    def best_val_acc(self) -> float:
        return max(self.val_acc) if self.val_acc else 0.0

    @property
    def best_epoch(self) -> int:
        return int(max(range(len(self.val_acc)), key=lambda i: self.val_acc[i])) if self.val_acc else -1

    @property
    def total_time(self) -> float:
        return sum(self.epoch_times)

    @property
    def overfit_gap(self) -> float:
        """Train minus val accuracy at the final epoch — the overfitting tell."""
        if not self.train_acc or not self.val_acc:
            return 0.0
        return self.train_acc[-1] - self.val_acc[-1]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "train_loss": self.train_loss,
            "train_acc": self.train_acc,
            "val_loss": self.val_loss,
            "val_acc": self.val_acc,
            "lrs": self.lrs,
            "grad_norms": self.grad_norms,
            "epoch_times": self.epoch_times,
            "trainable_at_epoch": self.trainable_at_epoch,
            "best_val_acc": self.best_val_acc,
            "best_epoch": self.best_epoch,
            "total_time": self.total_time,
            "overfit_gap": self.overfit_gap,
        }


# ---------------------------------------------------------------------------
# Single-pass helpers
# ---------------------------------------------------------------------------
def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    device: Optional[torch.device] = None,
    grad_clip: Optional[float] = None,
    track_grad_norm: bool = True,
) -> Tuple[float, float, float]:
    """
    One pass over `loader`. Training if `optimizer` is given, else evaluation.

    Returns (mean loss, accuracy, mean gradient norm).
    """
    device = device or config.get_device()
    training = optimizer is not None
    model.train() if training else model.eval()

    total_loss = 0.0
    correct = 0
    seen = 0
    grad_total = 0.0
    steps = 0

    for inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        with torch.set_grad_enabled(training):
            outputs = model(inputs)
            loss = criterion(outputs, targets)

        if training:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if grad_clip is not None:
                grad_total += safeguards.clip_gradients(model, grad_clip)
            elif track_grad_norm:
                grad_total += safeguards.grad_norm(model)
            optimizer.step()
            steps += 1

        batch = targets.size(0)
        total_loss += float(loss.detach()) * batch
        correct += int((outputs.argmax(1) == targets).sum())
        seen += batch

    return (
        total_loss / max(1, seen),
        correct / max(1, seen),
        grad_total / max(1, steps) if steps else 0.0,
    )


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    criterion: Optional[nn.Module] = None,
    device: Optional[torch.device] = None,
) -> Tuple[float, float]:
    """Validation pass. Returns (loss, accuracy)."""
    criterion = criterion or nn.CrossEntropyLoss()
    loss, acc, _ = run_epoch(model, loader, criterion, None, device)
    return loss, acc


# ---------------------------------------------------------------------------
# The loop
# ---------------------------------------------------------------------------
def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    cfg: RunConfig,
    unfreezer: Optional[freezing.GradualUnfreezer] = None,
    verbose: bool = True,
    progress_fn: Optional[Callable[[int, Dict[str, float]], None]] = None,
) -> History:
    """
    Train `model` according to `cfg`, returning its `History`.

    The model is expected to have had its freezing decision applied already (via
    `freezing.set_trainable`) — this function does not decide what is trainable,
    it only respects that decision. Keeping those two concerns apart is what lets
    a notebook set up four differently-frozen models and run them through the
    identical loop, which is the only way the comparison is fair.

    Three details in here are the ones that bite people:

    1. **The optimizer is built from `requires_grad=True` parameters only.** If
       you unfreeze more later, the optimizer does not know about the new
       parameters — hence the rebuild inside the gradual-unfreezing branch.
    2. **BatchNorm re-freezing happens every epoch**, because `model.train()`
       (called inside `run_epoch`) puts every BN module back into training mode.
    3. **Warmup steps at the start of the epoch**, before any batch is seen.
    """
    device = config.get_device()
    model.to(device)

    trainable = [n for n, _ in _trainable_groups(model, cfg.arch)]
    frozen_mods = freezing.frozen_modules_for(model, trainable, cfg.arch)

    def build_opt() -> torch.optim.Optimizer:
        groups = freezing.param_groups(
            model,
            head_lr=cfg.head_lr,
            backbone_lr=cfg.backbone_lr,
            arch=cfg.arch,
            layer_decay=cfg.extra.get("layer_decay"),
            weight_decay=cfg.weight_decay,
        )
        if not groups:
            raise ValueError(
                "No trainable parameters. Did you call set_trainable(model, 'none')? "
                "At minimum the head must be trainable."
            )
        return safeguards.build_optimizer(groups, cfg.optimizer, cfg.momentum, cfg.weight_decay)

    optimizer = build_opt()
    criterion = safeguards.build_criterion(cfg.label_smoothing)
    scheduler = safeguards.WarmupScheduler(
        optimizer, cfg.warmup_epochs, cfg.epochs, cfg.scheduler
    )
    stopper = (
        safeguards.EarlyStopping(patience=cfg.patience, restore_best=cfg.restore_best)
        if cfg.patience
        else None
    )

    history = History()

    for epoch in range(cfg.epochs):
        # --- gradual unfreezing: change the trainable set, then REBUILD the optimizer
        if unfreezer is not None and unfreezer.step(epoch):
            trainable = list(unfreezer.current_trainable)
            frozen_mods = freezing.frozen_modules_for(model, trainable, cfg.arch)
            optimizer = build_opt()
            scheduler = safeguards.WarmupScheduler(
                optimizer, 0, cfg.epochs - epoch, cfg.scheduler
            )
            if verbose:
                print(f"  ↳ unfroze → {unfreezer.current_spec} (optimizer rebuilt)")

        lrs = scheduler.step(epoch)

        # --- BatchNorm: `model.train()` inside run_epoch will undo this, so it must
        #     be re-applied every epoch, not once at setup.
        if cfg.freeze_bn_stats and frozen_mods:
            model.train()
            freezing.apply_bn_freeze_hook(model, frozen_mods)

        t0 = time.time()
        tr_loss, tr_acc, gnorm = run_epoch(
            model, train_loader, criterion, optimizer, device, cfg.grad_clip
        )
        va_loss, va_acc = evaluate_model(model, val_loader, criterion, device)
        elapsed = time.time() - t0

        history.train_loss.append(tr_loss)
        history.train_acc.append(tr_acc)
        history.val_loss.append(va_loss)
        history.val_acc.append(va_acc)
        history.lrs.append(lrs)
        history.grad_norms.append(gnorm)
        history.epoch_times.append(elapsed)
        history.trainable_at_epoch.append(list(trainable))

        if verbose:
            print(
                f"epoch {epoch + 1:>2}/{cfg.epochs}  "
                f"train_loss={tr_loss:.4f} train_acc={tr_acc:.3f}  "
                f"val_loss={va_loss:.4f} val_acc={va_acc:.3f}  "
                f"|g|={gnorm:.2f}  lr={lrs[0]:.2e}  {elapsed:.1f}s"
            )
        if progress_fn:
            progress_fn(epoch, {"train_acc": tr_acc, "val_acc": va_acc, "val_loss": va_loss})

        if stopper is not None and stopper.step(va_acc, epoch, model):
            if verbose:
                print(
                    f"  ↳ early stop at epoch {epoch + 1}; best was epoch "
                    f"{stopper.best_epoch + 1} (val_acc={stopper.best_score:.3f})"
                )
            break

    if stopper is not None and cfg.restore_best:
        if stopper.restore(model) and verbose:
            print(f"  ↳ restored best weights from epoch {stopper.best_epoch + 1}")

    return history


def _trainable_groups(model: nn.Module, arch: str) -> List[Tuple[str, Any]]:
    """Which groups currently have at least one trainable parameter."""
    out = []
    for name, mods in freezing.layer_groups(model, arch).items():
        if any(p.requires_grad for m in mods for p in m.parameters()):
            out.append((name, mods))
    return out


# ---------------------------------------------------------------------------
# Linear probe on cached features — the fast path (see features.py).
# ---------------------------------------------------------------------------
def train_linear_probe(
    features_train: torch.Tensor,
    labels_train: torch.Tensor,
    features_val: torch.Tensor,
    labels_val: torch.Tensor,
    num_classes: int,
    epochs: int = 30,
    lr: float = 1e-2,
    weight_decay: float = 1e-4,
    seed: int = config.DEFAULT_SEED,
    verbose: bool = False,
) -> Tuple[nn.Module, History]:
    """
    Train ONLY a linear head on pre-extracted, frozen features.

    This is mathematically identical to training a frozen-backbone model with the
    head as the only trainable module — but because the backbone never runs again,
    it is 20–100x faster. That speed is what lets a live session run four or five
    genuine comparisons inside a 60-minute block on a laptop CPU.

    It also makes a conceptual point sharper than the slow path can: when the
    backbone is frozen, it is not part of the model being trained at all. It is a
    fixed preprocessing step, and your "deep learning" problem has collapsed into
    logistic regression on 512 numbers.
    """
    config.set_seed(seed)
    device = config.get_device()
    head = nn.Linear(features_train.shape[1], num_classes).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()

    xt = features_train.to(device)
    yt = labels_train.to(device)
    xv = features_val.to(device)
    yv = labels_val.to(device)

    history = History()
    for epoch in range(epochs):
        t0 = time.time()
        head.train()
        optimizer.zero_grad(set_to_none=True)
        out = head(xt)
        loss = criterion(out, yt)
        loss.backward()
        optimizer.step()

        head.eval()
        with torch.no_grad():
            tr_acc = float((out.argmax(1) == yt).float().mean())
            vout = head(xv)
            va_loss = float(criterion(vout, yv))
            va_acc = float((vout.argmax(1) == yv).float().mean())

        history.train_loss.append(float(loss.detach()))
        history.train_acc.append(tr_acc)
        history.val_loss.append(va_loss)
        history.val_acc.append(va_acc)
        history.lrs.append([lr])
        history.grad_norms.append(0.0)
        history.epoch_times.append(time.time() - t0)
        history.trainable_at_epoch.append(["head"])

        if verbose and (epoch + 1) % 10 == 0:
            print(f"  probe epoch {epoch + 1:>3}: train_acc={tr_acc:.3f} val_acc={va_acc:.3f}")

    return head, history
