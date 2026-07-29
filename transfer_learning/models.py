"""
models.py — loading a pre-trained network and giving it a new head.
===================================================================

WHY
---
A pre-trained classifier is two things bolted together: a **backbone** that turns
pixels into a feature vector, and a **head** — usually one linear layer — that
turns that vector into scores over the classes it was trained on. Transfer
learning is the observation that the first part is reusable and the second is
not. ImageNet's head predicts 1000 ImageNet classes; you want 2 or 10 of your
own, so the head must be thrown away and rebuilt. The backbone is the asset you
came for.

"What happens if you get this wrong?" Two classic mistakes live here:

1. **Keeping the old head** (or bolting a new one on without removing the old).
   You inherit 1000 output units and a mapping to labels that mean nothing for
   your task.
2. **Forgetting that a fresh head is random.** Its first gradients are large and
   meaningless. If the backbone is unfrozen at the same learning rate, those
   gradients flow straight back into carefully learned features and wreck them
   in the first few dozen steps. That is the catastrophic-forgetting mechanism
   this session demonstrates — and it starts *here*, in how you attach the head.

WHAT
----
* `build_model(arch, num_classes)` — pre-trained weights, head replaced, ready.
* `trainable_summary(model)` — the glass box: how many parameters are frozen, how
  many will actually be updated, and what fraction of the model that is. Print it
  after every freezing decision; it is the fastest way to catch a freeze that
  silently did not apply.
* `snapshot_backbone(model)` — a frozen copy of the starting features, used by
  `evaluate.feature_drift()` to *measure* how far fine-tuning moved the backbone.

HOW
---
Four torchvision architectures are registered, each with the attribute path to
its classifier so head surgery is uniform. ResNet-18 is the default because it is
small enough to fine-tune on a CPU inside a live session while still being a real
residual network rather than a toy.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from . import config


# ---------------------------------------------------------------------------
# Architecture registry
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ArchSpec:
    key: str
    tv_name: str  # torchvision constructor name
    weights_enum: str  # torchvision weights enum name
    head_attr: str  # attribute holding the classifier
    note: str


ARCHITECTURES: Dict[str, ArchSpec] = {
    "resnet18": ArchSpec(
        "resnet18", "resnet18", "ResNet18_Weights", "fc",
        "11.7M params. The session default: small enough to fully fine-tune on a CPU.",
    ),
    "resnet50": ArchSpec(
        "resnet50", "resnet50", "ResNet50_Weights", "fc",
        "25.6M params. Stronger features, ~3x slower. Use with a GPU.",
    ),
    "mobilenet_v3_small": ArchSpec(
        "mobilenet_v3_small", "mobilenet_v3_small", "MobileNet_V3_Small_Weights", "classifier",
        "2.5M params. Fastest option; shows that the freezing grammar is not ResNet-specific.",
    ),
    "efficientnet_b0": ArchSpec(
        "efficientnet_b0", "efficientnet_b0", "EfficientNet_B0_Weights", "classifier",
        "5.3M params. Good accuracy per FLOP; heavier BatchNorm sensitivity.",
    ),
}


def available_architectures() -> str:
    lines = [f"{'key':<22}{'note'}"]
    lines.append("-" * 88)
    for spec in ARCHITECTURES.values():
        lines.append(f"{spec.key:<22}{spec.note}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Head surgery
# ---------------------------------------------------------------------------
def _replace_head(model: nn.Module, spec: ArchSpec, num_classes: int) -> nn.Module:
    """
    Swap the pre-trained classifier for a fresh one sized to *your* classes.

    ResNets expose a bare `fc` Linear. MobileNet/EfficientNet expose a
    `classifier` Sequential whose *last* element is the Linear — we replace only
    that element, preserving the dropout in front of it. Getting this wrong (e.g.
    replacing the whole Sequential) silently drops regularisation the architecture
    was designed with.
    """
    head = getattr(model, spec.head_attr)
    if isinstance(head, nn.Linear):
        setattr(model, spec.head_attr, nn.Linear(head.in_features, num_classes))
    elif isinstance(head, nn.Sequential):
        last_idx = max(i for i, m in enumerate(head) if isinstance(m, nn.Linear))
        head[last_idx] = nn.Linear(head[last_idx].in_features, num_classes)
    else:
        raise TypeError(f"Unsupported head type {type(head)} for {spec.key}")
    return model


def build_model(
    arch: str = "resnet18",
    num_classes: int = 2,
    pretrained: bool = True,
    device: Optional[torch.device] = None,
    seed: Optional[int] = None,
) -> nn.Module:
    """
    Build a network with a fresh head sized to `num_classes`.

    `pretrained=False` gives the same architecture with random weights — the
    from-scratch control. Every claim about transfer learning's value in this
    session is measured against that control on the identical data and schedule,
    because "94% accuracy" means nothing without knowing what you'd get without
    the pre-trained weights.

    The head is initialised *after* seeding, so two runs that differ only in
    freezing strategy start from the identical random head. That is what makes
    the comparison attributable to the strategy.
    """
    import torchvision.models as tvm

    if arch not in ARCHITECTURES:
        raise KeyError(f"Unknown arch {arch!r}. Available: {sorted(ARCHITECTURES)}")
    spec = ARCHITECTURES[arch]

    weights = None
    if pretrained:
        weights = getattr(tvm, spec.weights_enum).DEFAULT
    model = getattr(tvm, spec.tv_name)(weights=weights)

    if seed is not None:
        config.set_seed(seed)
    model = _replace_head(model, spec, num_classes)

    model.to(device or config.get_device())
    return model


def get_head(model: nn.Module, arch: str = "resnet18") -> nn.Module:
    return getattr(model, ARCHITECTURES[arch].head_attr)


def head_attr(arch: str = "resnet18") -> str:
    return ARCHITECTURES[arch].head_attr


def feature_dim(model: nn.Module, arch: str = "resnet18") -> int:
    """Width of the vector the backbone produces — the input size of the head."""
    head = get_head(model, arch)
    if isinstance(head, nn.Linear):
        return head.in_features
    linear = [m for m in head if isinstance(m, nn.Linear)]
    return linear[-1].in_features


# ---------------------------------------------------------------------------
# The glass box — always print this after a freezing decision.
# ---------------------------------------------------------------------------
@dataclass
class ParamSummary:
    total: int
    trainable: int
    frozen: int
    trainable_pct: float
    trainable_modules: List[str]

    def __str__(self) -> str:
        return (
            f"total={self.total:,}  trainable={self.trainable:,} "
            f"({self.trainable_pct:.1f}%)  frozen={self.frozen:,}"
        )


def trainable_summary(model: nn.Module, max_modules: int = 8) -> ParamSummary:
    """
    Count what will actually be updated.

    This is the single most useful diagnostic in the session. `requires_grad=False`
    is easy to apply to the wrong object — a copy of the parameter list, a module
    you re-created afterwards, a head you replaced *after* freezing — and nothing
    raises an error when you do. The parameter count does not lie: if you meant to
    train only the head of a ResNet-18 and this says 11.2M trainable, your freeze
    did not take effect.
    """
    total = trainable = 0
    modules: List[str] = []
    for name, p in model.named_parameters():
        total += p.numel()
        if p.requires_grad:
            trainable += p.numel()
            top = name.split(".")[0]
            if top not in modules:
                modules.append(top)
    return ParamSummary(
        total=total,
        trainable=trainable,
        frozen=total - trainable,
        trainable_pct=100.0 * trainable / total if total else 0.0,
        trainable_modules=modules[:max_modules],
    )


def print_trainable_summary(model: nn.Module, label: str = "") -> ParamSummary:
    s = trainable_summary(model)
    prefix = f"[{label}] " if label else ""
    print(f"{prefix}{s}")
    print(f"{prefix}trainable top-level modules: {', '.join(s.trainable_modules) or '(none)'}")
    return s


# ---------------------------------------------------------------------------
# Snapshots — how we measure forgetting later.
# ---------------------------------------------------------------------------
def snapshot_backbone(model: nn.Module) -> Dict[str, torch.Tensor]:
    """
    Detached CPU copy of every parameter, taken before training.

    `evaluate.weight_drift()` and `evaluate.feature_drift()` compare against this
    to answer "how far did the backbone actually move?" — turning catastrophic
    forgetting from a story into a number.
    """
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def clone_model(model: nn.Module) -> nn.Module:
    """Deep copy, used to keep an untouched reference model alongside a trained one."""
    return copy.deepcopy(model)


def count_layers(model: nn.Module) -> int:
    return sum(1 for _ in model.modules())


def describe_model(model: nn.Module, arch: str = "resnet18") -> str:
    s = trainable_summary(model)
    return (
        f"{arch}: {s.total:,} params, feature dim {feature_dim(model, arch)}, "
        f"{count_layers(model)} modules, device={next(model.parameters()).device}"
    )
