"""
config.py — device, seeding, and run configuration.
===================================================

WHY
---
Two things silently ruin a teaching session about transfer learning: a notebook
that takes twenty minutes because it landed on the CPU when a GPU was available,
and a result that changes every time you re-run it so nobody can trust the
comparison you just made. This module removes both. Everything in the package
asks `config.get_device()` for its device and `config.set_seed()` for its
randomness, so every notebook behaves identically on a laptop, on Apple Silicon,
and on a Colab GPU.

"What happens if you get this wrong?" If you do not seed, the difference you
attribute to *freezing strategy* may just be the difference between two random
head initialisations. Every claim in this session is a comparison, and an
unseeded comparison is not evidence.

WHAT
----
* device   — CUDA if present, else Apple MPS, else CPU. Overridable via `TL_DEVICE`.
* seeding  — seeds Python, NumPy and torch, and (optionally) forces deterministic
             kernels. Determinism costs a little speed; we default it ON because
             reproducible teaching beats fast teaching.
* RunConfig — one frozen dataclass carrying every knob a run needs, so an
             experiment is a *value* you can print, store in a result file, and
             compare against another run. This is what makes `data/results/*.json`
             self-describing.

HOW
---
`get_device()` is cached, so repeated calls are free. `set_seed()` returns the
seed it used, which lets callers record it. `RunConfig` is deliberately flat and
JSON-serialisable — a run's configuration and its result live in one file.
"""
from __future__ import annotations

import dataclasses
import functools
import os
import random
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np
import torch

# The seed every notebook uses unless it says otherwise. Referenced in the docs,
# so changing it invalidates recorded results.
DEFAULT_SEED = 42


# ---------------------------------------------------------------------------
# Device selection — one place, so no notebook ever hardcodes "cuda" or "cpu".
# ---------------------------------------------------------------------------
@functools.lru_cache(maxsize=1)
def get_device() -> torch.device:
    """
    Best available device: CUDA → MPS (Apple Silicon) → CPU.

    Override with the `TL_DEVICE` environment variable, e.g. `TL_DEVICE=cpu`,
    which is how the notebooks force a fair CPU-vs-CPU timing comparison even on
    a machine that has a GPU.
    """
    forced = os.getenv("TL_DEVICE")
    if forced:
        return torch.device(forced)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def device_name() -> str:
    """Human-readable device label for printing at the top of a notebook."""
    dev = get_device()
    if dev.type == "cuda":
        return f"cuda ({torch.cuda.get_device_name(0)})"
    if dev.type == "mps":
        return "mps (Apple Silicon GPU)"
    return "cpu"


def describe_environment() -> Dict[str, Any]:
    """Everything worth recording alongside a result. Printed by every notebook."""
    return {
        "torch": torch.__version__,
        "device": device_name(),
        "threads": torch.get_num_threads(),
    }


# ---------------------------------------------------------------------------
# Seeding — the difference between a comparison and a coincidence.
# ---------------------------------------------------------------------------
def set_seed(seed: int = DEFAULT_SEED, deterministic: bool = True) -> int:
    """
    Seed Python, NumPy and torch. With `deterministic=True` we also ask cuDNN for
    reproducible kernels.

    Note the honest caveat: on MPS and with some CUDA ops, bit-exact determinism
    is not guaranteed even after this call. Seeding removes the *large* sources of
    run-to-run variance (data order, weight init, augmentation), which is what
    makes the strategy comparisons in this session trustworthy. It does not make
    two different machines agree to the fourth decimal place.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.benchmark = True
    return seed


def seed_worker(worker_id: int) -> None:
    """DataLoader `worker_init_fn` — keeps multi-worker shuffling reproducible."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


# ---------------------------------------------------------------------------
# RunConfig — an experiment as a printable, storable value.
# ---------------------------------------------------------------------------
@dataclass
class RunConfig:
    """
    Every knob one training run needs. Because it is a dataclass, a run's config
    can be written straight into its result file — which is how the numbers in the
    teaching docs stay traceable to the run that produced them.

    The fields map one-to-one onto the session's decision points:
      `trainable` → what to freeze          (the partial-retraining decision)
      `head_lr` / `backbone_lr` → how fast  (the discriminative-LR safeguard)
      `warmup_epochs`, `patience` → when to stop and how to start safely
    """

    # --- identity -----------------------------------------------------------
    name: str = "run"
    dataset: str = "hymenoptera"
    arch: str = "resnet18"

    # --- the freezing decision ---------------------------------------------
    pretrained: bool = True
    # A freezing spec understood by transfer_learning.freezing.set_trainable,
    # e.g. "head", "layer4+", "all", "none".
    trainable: str = "head"
    freeze_bn_stats: bool = True

    # --- the optimisation decision -----------------------------------------
    epochs: int = 5
    batch_size: int = 32
    head_lr: float = 1e-3
    backbone_lr: Optional[float] = None  # None → same as head_lr (the naive default)
    weight_decay: float = 1e-4
    optimizer: str = "adamw"
    momentum: float = 0.9  # used only by SGD

    # --- the safeguards -----------------------------------------------------
    warmup_epochs: int = 0
    scheduler: Optional[str] = None  # None | "cosine" | "step"
    patience: Optional[int] = None  # None → no early stopping
    grad_clip: Optional[float] = None
    label_smoothing: float = 0.0
    restore_best: bool = True

    # --- data ---------------------------------------------------------------
    image_size: int = 160  # 160 not 224: ~2x faster on CPU, negligible accuracy cost here
    train_subset: Optional[int] = None  # cap images per class, for speed
    val_subset: Optional[int] = None
    augment: bool = True
    num_workers: int = 0  # 0 is the safe default in notebooks/Colab

    # --- reproducibility ----------------------------------------------------
    seed: int = DEFAULT_SEED

    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    def replace(self, **changes: Any) -> "RunConfig":
        """Return a copy with fields changed — how notebooks build A/B comparisons."""
        return dataclasses.replace(self, **changes)

    def summary(self) -> str:
        """One-line description, used in comparison tables and chart labels."""
        blr = "same as head" if self.backbone_lr is None else f"{self.backbone_lr:g}"
        return (
            f"{self.name}: arch={self.arch} pretrained={self.pretrained} "
            f"trainable={self.trainable!r} head_lr={self.head_lr:g} backbone_lr={blr} "
            f"epochs={self.epochs}"
        )
