"""
freezing.py — the core module: deciding what learns and what stays still.
=========================================================================

WHY
---
This is the module the session exists for. Everything else — data loading,
training loops, plotting — you already know how to do. The transfer-learning
skill is the ability to answer *"which parts of this network should be allowed to
change?"* and to implement that answer without introducing a silent bug.

A pre-trained backbone is not one undifferentiated blob. It is a **hierarchy**.
Early layers detect edges, colours and textures — these are close to universal,
which is why an ImageNet-trained edge detector works fine on satellite imagery.
Late layers detect composed, class-specific structure — *dog faces*, *car
wheels* — and these are the parts that are wrong for your task. So the depth at
which you draw the freeze line is not arbitrary: **you freeze the part that
generalises and retrain the part that specialises.**

"What happens if you get this wrong?"

* **Freeze too much** (frozen backbone on a far domain) — the model can only
  form linear combinations of features that were never built for your data. You
  hit an accuracy ceiling and no amount of extra epochs moves it.
* **Freeze too little** (everything trainable, small dataset) — millions of
  parameters chase a few hundred images. Overfitting, plus the forgetting
  failure below.
* **Freeze the parameters but not the BatchNorm statistics** — the sneakiest bug
  in this file. `requires_grad=False` stops *gradient* updates, but BatchNorm's
  running mean and variance are **buffers**, not parameters, and they keep
  updating on every forward pass in train mode. Your "frozen" backbone quietly
  drifts, and you cannot see it in the parameter count. See `freeze_batchnorm`.

WHAT
----
A small grammar for expressing a freezing decision, so that a strategy is a
*string you can put in a config and a results file* rather than a block of
imperative code:

| spec        | meaning |
|-------------|---------|
| `"none"`    | nothing trains (pure frozen feature extractor) |
| `"head"`    | only the new classifier trains — **partial retraining** |
| `"layer4+"` | that group and every group after it, head included |
| `"layer3+"` | deeper unfreezing |
| `"all"`     | full fine-tuning |
| `"layer2,layer4"` | explicit list, if you want to be exotic |

Plus the two mechanisms that make unfreezing *safe*:

* **Discriminative learning rates** — `param_groups()` gives the backbone a much
  smaller LR than the head. Standard practice is a 10–100x gap. This is the single
  most effective guard against catastrophic forgetting.
* **Gradual unfreezing** — `GradualUnfreezer` trains the head first and releases
  deeper groups on a schedule, so the head has stopped emitting large random
  gradients before the backbone is ever exposed to them.

HOW
---
`layer_groups()` returns an **ordered** mapping from group name to modules,
shallow-to-deep, for ResNet, MobileNetV3 and EfficientNet. Order is what gives
`"layer4+"` its meaning, and what lets layer-wise LR decay assign a smaller rate
the deeper into the frozen past you go.
"""
from __future__ import annotations

from collections import OrderedDict
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from .models import ARCHITECTURES, head_attr

HEAD_GROUP = "head"


# ---------------------------------------------------------------------------
# Layer groups — the vocabulary of a freezing decision.
# ---------------------------------------------------------------------------
def layer_groups(model: nn.Module, arch: str = "resnet18") -> "OrderedDict[str, List[nn.Module]]":
    """
    Ordered shallow → deep grouping of the network, ending with the head.

    The ordering is the whole point. "Shallower than X" and "deeper than X" are
    only meaningful because this mapping is ordered, and every other function in
    this module — `"layer4+"` parsing, layer-wise LR decay, gradual unfreezing —
    is defined in terms of position in this sequence.
    """
    groups: "OrderedDict[str, List[nn.Module]]" = OrderedDict()

    if arch.startswith("resnet"):
        groups["stem"] = [model.conv1, model.bn1]
        for i in range(1, 5):
            groups[f"layer{i}"] = [getattr(model, f"layer{i}")]
    elif arch.startswith("mobilenet") or arch.startswith("efficientnet"):
        # These expose one long `features` Sequential. Split it into four
        # near-equal blocks so the same "block3+" grammar works here too.
        feats = list(model.features)
        groups["stem"] = [feats[0]]
        rest = feats[1:]
        n = max(1, len(rest) // 4)
        for i in range(4):
            chunk = rest[i * n : (i + 1) * n] if i < 3 else rest[3 * n :]
            if chunk:
                groups[f"block{i + 1}"] = list(chunk)
    else:
        raise KeyError(f"No layer-group map for arch {arch!r}")

    groups[HEAD_GROUP] = [getattr(model, head_attr(arch))]
    return groups


def group_names(model: nn.Module, arch: str = "resnet18") -> List[str]:
    return list(layer_groups(model, arch).keys())


def describe_groups(model: nn.Module, arch: str = "resnet18") -> str:
    """Printable shallow→deep map with parameter counts. Used in notebook 04."""
    lines = [f"{'group':<10}{'params':>14}   role"]
    lines.append("-" * 74)
    roles = {
        "stem": "edges, colour blobs — near-universal",
        "layer1": "simple textures — transfers almost everywhere",
        "layer2": "texture combinations — usually transfers",
        "layer3": "object parts — transfers if domains are related",
        "layer4": "class-specific composition — most ImageNet-specific",
        "block1": "simple textures — transfers almost everywhere",
        "block2": "texture combinations — usually transfers",
        "block3": "object parts — transfers if domains are related",
        "block4": "class-specific composition — most ImageNet-specific",
        HEAD_GROUP: "YOUR classes — always randomly initialised, always trained",
    }
    for name, modules in layer_groups(model, arch).items():
        n = sum(p.numel() for m in modules for p in m.parameters())
        lines.append(f"{name:<10}{n:>14,}   {roles.get(name, '')}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# The freezing grammar.
# ---------------------------------------------------------------------------
def parse_spec(spec: str, names: Sequence[str]) -> List[str]:
    """
    Turn a freezing spec into the explicit list of trainable group names.

    Raises on an unknown group name rather than silently training nothing —
    a typo'd spec that quietly froze the whole network would produce a confusing
    flat loss curve and cost a learner twenty minutes.
    """
    spec = spec.strip().lower()
    names = list(names)

    if spec == "all":
        return names
    if spec in ("none", ""):
        return []
    if spec == HEAD_GROUP:
        return [HEAD_GROUP]

    if spec.endswith("+"):
        base = spec[:-1]
        if base not in names:
            raise ValueError(f"Unknown group {base!r}. Available: {names}")
        return names[names.index(base) :]

    requested = [s.strip() for s in spec.split(",") if s.strip()]
    unknown = [r for r in requested if r not in names]
    if unknown:
        raise ValueError(f"Unknown group(s) {unknown}. Available: {names}")
    return requested


def set_trainable(
    model: nn.Module,
    spec: str = "head",
    arch: str = "resnet18",
    freeze_bn_stats: bool = True,
) -> List[str]:
    """
    Apply a freezing decision. Returns the list of groups left trainable.

    Order matters here and is deliberate:
      1. Freeze **everything** first. Starting from a known state means a spec can
         never leave a stale `requires_grad=True` behind from a previous call —
         which is exactly the bug you hit when a notebook cell is re-run.
      2. Unfreeze the requested groups.
      3. Handle BatchNorm statistics separately, because they are buffers and
         `requires_grad` has no effect on them at all.
    """
    groups = layer_groups(model, arch)
    trainable = parse_spec(spec, list(groups.keys()))

    for p in model.parameters():  # step 1 — known state
        p.requires_grad = False

    for name in trainable:  # step 2
        for module in groups[name]:
            for p in module.parameters():
                p.requires_grad = True

    if freeze_bn_stats:  # step 3
        frozen = [n for n in groups if n not in trainable]
        freeze_batchnorm(model, [m for n in frozen for m in groups[n]])

    return trainable


# ---------------------------------------------------------------------------
# BatchNorm — the bug you cannot see in a parameter count.
# ---------------------------------------------------------------------------
def freeze_batchnorm(model: nn.Module, modules: Optional[Iterable[nn.Module]] = None) -> int:
    """
    Stop BatchNorm layers from updating their running statistics.

    BatchNorm holds two *parameters* (weight, bias) and two *buffers*
    (running_mean, running_var). `requires_grad=False` freezes the first pair and
    does nothing whatsoever to the second. In train mode, every forward pass
    updates the buffers toward the current batch's statistics — so a "frozen"
    backbone fed your new domain drifts away from its pre-trained calibration
    without a single gradient step.

    **Is that bad? It depends — and that is the actual lesson.** Measured in this
    package (`data/results/batchnorm_trap.json`, reproduced in notebook 03):

      * On a **far** domain, letting the statistics adapt helps **a lot**
        (+17 points on EuroSAT). Recalibrating to your data's brightness and
        contrast distribution is essentially free domain adaptation, and it costs
        no trainable parameters.
      * On a **near** domain it still helps, but only **modestly** (+2 points on
        hymenoptera) — the pre-trained calibration was already close to right.

    So this function is emphatically *not* a universal "fix", and freezing is not
    automatically the safe choice. The real problem with unfrozen BN statistics is
    that they are **invisible and uncontrolled**: your parameter count says the
    backbone is frozen when it is not, your "frozen baseline" is not actually
    frozen so every comparison against it is confounded, and your results shift
    when you change batch size — because small batches produce noisy statistics.

    Freeze them when you need a *clean* frozen baseline to compare against, or
    when batches are small. Leave them adapting, deliberately and in writing, when
    you have measured that it helps.

    Returns the number of BatchNorm modules affected.

    Caveat worth saying out loud in class: this must be re-applied after every
    `model.train()` call, since `.train()` walks the whole tree and puts BN back
    into training mode. That is what `apply_bn_freeze_hook` is for.
    """
    targets = list(modules) if modules is not None else [model]
    count = 0
    for root in targets:
        for m in root.modules():
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                m.eval()
                m.momentum = 0.0
                count += 1
    return count


def apply_bn_freeze_hook(model: nn.Module, frozen_modules: Sequence[nn.Module]) -> None:
    """
    Re-assert BN freezing after `model.train()`.

    `train.py` calls this at the top of every epoch. Without it, freezing BN once
    at setup time is undone the moment the training loop switches modes — a bug
    that produces a *slightly* worse number rather than an obvious failure, which
    is what makes it worth a dedicated function and this comment.
    """
    freeze_batchnorm(model, frozen_modules)


def frozen_modules_for(model: nn.Module, trainable: Sequence[str], arch: str = "resnet18") -> List[nn.Module]:
    groups = layer_groups(model, arch)
    return [m for name, mods in groups.items() if name not in trainable for m in mods]


# ---------------------------------------------------------------------------
# Discriminative learning rates — the main safeguard when you unfreeze.
# ---------------------------------------------------------------------------
def param_groups(
    model: nn.Module,
    head_lr: float = 1e-3,
    backbone_lr: Optional[float] = None,
    arch: str = "resnet18",
    layer_decay: Optional[float] = None,
    weight_decay: float = 1e-4,
) -> List[Dict]:
    """
    Build optimizer parameter groups with per-depth learning rates.

    The asymmetry this encodes is the central safeguard of full fine-tuning:

      * the **head** is random and knows nothing → it needs a large LR to learn
        fast;
      * the **backbone** is already excellent → it needs a tiny LR, because every
        step is a step *away* from a good solution unless the gradient is
        genuinely informative.

    Using one LR for both is the naive default, and it is precisely what produces
    the collapse demonstrated in notebook 05.

    `layer_decay` (e.g. 0.75) additionally scales the LR *down* with depth into
    the past: `layer4` gets `backbone_lr`, `layer3` gets `backbone_lr * 0.75`,
    and so on. Earlier layers hold the most general, most reusable features, so
    they are the ones you least want to disturb.

    Only parameters with `requires_grad=True` are included — passing frozen
    parameters to an optimizer wastes memory on optimizer state and, with
    weight decay, can still *shrink* frozen weights on some optimizers.
    """
    if backbone_lr is None:
        backbone_lr = head_lr

    groups = layer_groups(model, arch)
    names = list(groups.keys())
    backbone_names = [n for n in names if n != HEAD_GROUP]

    out: List[Dict] = []
    for name in names:
        params = [p for m in groups[name] for p in m.parameters() if p.requires_grad]
        if not params:
            continue
        if name == HEAD_GROUP:
            lr = head_lr
        elif layer_decay is not None:
            # depth 0 = deepest backbone group, growing as we walk shallower
            depth = len(backbone_names) - 1 - backbone_names.index(name)
            lr = backbone_lr * (layer_decay**depth)
        else:
            lr = backbone_lr
        out.append({"params": params, "lr": lr, "weight_decay": weight_decay, "name": name})
    return out


def describe_param_groups(groups: Sequence[Dict]) -> str:
    lines = [f"{'group':<10}{'lr':>12}{'params':>14}"]
    lines.append("-" * 36)
    for g in groups:
        n = sum(p.numel() for p in g["params"])
        lines.append(f"{g.get('name', '?'):<10}{g['lr']:>12.2e}{n:>14,}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Gradual unfreezing.
# ---------------------------------------------------------------------------
class GradualUnfreezer:
    """
    Release the network one group at a time, deepest first.

    The reasoning is a direct consequence of the head-initialisation problem: a
    randomly initialised head produces large, uninformative gradients for the
    first few hundred steps. If the backbone is trainable during that window,
    those gradients corrupt it. Training the head alone first lets it reach a
    sensible state, *then* exposes the backbone — by which point the gradients
    flowing back are actually about the task.

    **Do not mistake this for a substitute for a correct learning rate.** Measured
    in `data/results/gradual_unfreezing.json`: with the backbone still at the
    head's 1e-3, a gradual schedule barely improves on unfreezing everything at
    once, and its *best* epoch lands **before the first unfreeze** — meaning
    unfreezing never helped at any point. Each unfreeze event simply re-injects
    the damage in smaller instalments. Pair it with a discriminative backbone LR
    and the same schedule is stable, with near-zero feature drift.

    Scheduling controls *when* the backbone is exposed; the learning rate controls
    *how hard it is hit*. You need both.

    Example schedule on a ResNet: epochs 0–1 head only, epoch 2 adds `layer4`,
    epoch 4 adds `layer3`.

        unfreezer = GradualUnfreezer(model, schedule={0: "head", 2: "layer4+", 4: "layer3+"})
        for epoch in range(n):
            if unfreezer.step(epoch):        # returns True when the set changed
                optimizer = rebuild(...)     # NOTE: you must rebuild the optimizer

    That last point is a real trap: an optimizer captures its parameter list at
    construction time. Newly unfrozen parameters are not in it, so they will
    never be updated no matter what `requires_grad` says. `step()` returning True
    is your signal to rebuild.
    """

    def __init__(
        self,
        model: nn.Module,
        schedule: Dict[int, str],
        arch: str = "resnet18",
        freeze_bn_stats: bool = True,
    ):
        self.model = model
        self.schedule = dict(sorted(schedule.items()))
        self.arch = arch
        self.freeze_bn_stats = freeze_bn_stats
        self.current_spec: Optional[str] = None
        self.current_trainable: List[str] = []

    def step(self, epoch: int) -> bool:
        """Apply the schedule for `epoch`. True if the trainable set changed."""
        applicable = [e for e in self.schedule if e <= epoch]
        if not applicable:
            return False
        spec = self.schedule[max(applicable)]
        if spec == self.current_spec:
            return False
        self.current_trainable = set_trainable(self.model, spec, self.arch, self.freeze_bn_stats)
        self.current_spec = spec
        return True

    def describe(self) -> str:
        return " → ".join(f"epoch {e}: {s}" for e, s in self.schedule.items())


def default_unfreeze_schedule(total_epochs: int, arch: str = "resnet18") -> Dict[int, str]:
    """
    A sane gradual-unfreeze schedule: head for the first third, then release the
    deepest block, then the next one. Deliberately conservative — it never
    unfreezes the stem, whose features are the most general and least worth
    disturbing.
    """
    deep = "layer4+" if arch.startswith("resnet") else "block4+"
    mid = "layer3+" if arch.startswith("resnet") else "block3+"
    third = max(1, total_epochs // 3)
    return {0: HEAD_GROUP, third: deep, 2 * third: mid}
