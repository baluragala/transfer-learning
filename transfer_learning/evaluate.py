"""
evaluate.py — metrics, including the ones that make forgetting visible.
=======================================================================

WHY
---
Accuracy tells you *that* a fine-tune went badly. It does not tell you *why*, and
the two candidate causes need opposite fixes:

* **Overfitting** — the model memorised your small training set. Fix: more
  regularisation, augmentation, early stopping, freeze more.
* **Catastrophic forgetting** — the update steps destroyed pre-trained features
  that were working. Fix: lower the backbone LR, add warmup, unfreeze gradually.

Both look like "validation accuracy is disappointing". So this module adds two
measurements that separate them: **weight drift** (how far parameters moved from
their pre-trained values) and **feature drift** (how differently the backbone now
represents the same images). High drift plus poor accuracy is forgetting. Low
drift plus a big train/val gap is overfitting.

"What happens if you get this wrong?" You apply the overfitting fix to a
forgetting problem — adding dropout and augmentation to a model whose real issue
is a 1e-3 learning rate on a pre-trained backbone — and nothing improves, because
you treated the symptom of a different disease.

WHAT / HOW
----------
Standard metrics (accuracy, per-class accuracy, confusion matrix, top-k) plus:
* `weight_drift()`   — relative L2 change per layer group vs. a snapshot.
* `feature_drift()`  — mean cosine distance between a reference backbone's
                       features and the current one's, on the same images.
* `inference_latency()` — because "does it fit the deployment budget" is part of
                       "performance needs" in the decision framework.
* `diagnose()`       — takes the numbers and names the likely failure mode.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from . import config
from .features import as_feature_extractor


# ---------------------------------------------------------------------------
# Standard metrics
# ---------------------------------------------------------------------------
@dataclass
class EvalResult:
    accuracy: float
    loss: float
    per_class_acc: Dict[str, float] = field(default_factory=dict)
    confusion: Optional[np.ndarray] = field(default=None, repr=False)
    top_k: Dict[int, float] = field(default_factory=dict)
    n: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "accuracy": self.accuracy,
            "loss": self.loss,
            "per_class_acc": self.per_class_acc,
            "confusion": self.confusion.tolist() if self.confusion is not None else None,
            "top_k": {str(k): v for k, v in self.top_k.items()},
            "n": self.n,
        }

    def __str__(self) -> str:
        worst = min(self.per_class_acc.items(), key=lambda kv: kv[1]) if self.per_class_acc else None
        s = f"accuracy={self.accuracy:.4f} loss={self.loss:.4f} n={self.n}"
        if worst:
            s += f"  worst class: {worst[0]} @ {worst[1]:.3f}"
        return s


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    classes: Sequence[str],
    device: Optional[torch.device] = None,
    top_k: Sequence[int] = (1,),
) -> EvalResult:
    """
    Full evaluation pass.

    Per-class accuracy is reported alongside the headline number because a mean
    hides the interesting failure. On EuroSAT, a frozen backbone can look
    respectable overall while being near-useless on the two classes that need
    texture discrimination ImageNet never had to learn — and *that* is the
    evidence that unfreezing is required, not the average.
    """
    device = device or config.get_device()
    model.to(device).eval()
    criterion = nn.CrossEntropyLoss()

    n_classes = len(classes)
    confusion = np.zeros((n_classes, n_classes), dtype=int)
    total_loss = 0.0
    seen = 0
    topk_hits = {k: 0 for k in top_k}

    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)
        outputs = model(inputs)
        total_loss += float(criterion(outputs, targets)) * targets.size(0)
        seen += targets.size(0)

        preds = outputs.argmax(1)
        for t, p in zip(targets.cpu().numpy(), preds.cpu().numpy()):
            confusion[t, p] += 1

        maxk = min(max(top_k), n_classes)
        _, topk_idx = outputs.topk(maxk, dim=1)
        for k in top_k:
            kk = min(k, n_classes)
            topk_hits[k] += int((topk_idx[:, :kk] == targets.unsqueeze(1)).any(1).sum())

    correct = int(np.trace(confusion))
    per_class = {}
    for i, name in enumerate(classes):
        denom = confusion[i].sum()
        per_class[name] = float(confusion[i, i] / denom) if denom else float("nan")

    return EvalResult(
        accuracy=correct / max(1, seen),
        loss=total_loss / max(1, seen),
        per_class_acc=per_class,
        confusion=confusion,
        top_k={k: v / max(1, seen) for k, v in topk_hits.items()},
        n=seen,
    )


# ---------------------------------------------------------------------------
# Drift — the forgetting measurements.
# ---------------------------------------------------------------------------
def weight_drift(
    model: nn.Module,
    snapshot: Dict[str, torch.Tensor],
    arch: str = "resnet18",
    exclude_head: bool = True,
) -> Dict[str, float]:
    """
    Relative L2 change per layer group since `snapshot` (from
    `models.snapshot_backbone`), i.e. ||now - then|| / ||then||.

    Read it as "what fraction of this layer's magnitude was rewritten". A frozen
    group must read exactly 0.0 — if it does not, your freeze did not take, and
    this is the check that catches it. A healthy fine-tune shows small values
    concentrated in the deepest groups. A run at too high a learning rate shows
    large values spread through the *early* groups, which is the signature of
    destroying general-purpose features.

    **Parameters only.** BatchNorm's `running_mean`/`running_var` are buffers, and
    they move for a completely different reason — forward passes, not gradient
    steps. Mixing them in here would make a gradient-free BN drift look like a
    weight update. Measure that separately with `bn_stat_drift()`; keeping the two
    apart is what lets you attribute a change to the right mechanism.

    The head is excluded by default: it was randomly initialised, so it is
    *supposed* to change completely and including it would swamp the signal.
    """
    from .freezing import HEAD_GROUP, layer_groups

    groups = layer_groups(model, arch)
    current = model.state_dict()

    # Map each module object to its FULLY-QUALIFIED name ("layer1.0.conv1").
    # Matching on relative names instead is a trap: `layer1`'s parameters are
    # named "0.conv1.weight", which is also a suffix of "layer2.0.conv1.weight",
    # so every group would match every other group's parameters and all groups
    # would report near-identical drift.
    qualified: Dict[int, str] = {id(m): name for name, m in model.named_modules()}
    param_names = {name for name, _ in model.named_parameters()}

    out: Dict[str, float] = {}
    for gname, modules in groups.items():
        if exclude_head and gname == HEAD_GROUP:
            continue
        prefixes = [qualified[id(m)] for m in modules if id(m) in qualified]
        if not prefixes:
            continue

        num = 0.0
        den = 0.0
        for key, tensor in current.items():
            if key not in param_names:  # skip buffers — see bn_stat_drift()
                continue
            if not any(key == p or key.startswith(p + ".") for p in prefixes):
                continue
            if key not in snapshot or not torch.is_floating_point(tensor):
                continue
            before = snapshot[key].to(tensor.device).float()
            after = tensor.float()
            if before.shape != after.shape:
                continue
            num += float((after - before).norm(2) ** 2)
            den += float(before.norm(2) ** 2)
        if den > 0:
            out[gname] = float(np.sqrt(num / den))
    return out


def bn_stat_drift(
    model: nn.Module,
    snapshot: Dict[str, torch.Tensor],
    arch: str = "resnet18",
) -> Dict[str, float]:
    """
    Relative change in BatchNorm **running statistics** per layer group.

    The companion to `weight_drift`, and the reason the two are separate. BN
    buffers move without any gradient: every forward pass in train mode nudges
    `running_mean` and `running_var` toward the current batch. So a backbone can
    read 0.0000 weight drift — genuinely not learning — while its BN statistics
    quietly recalibrate to your new domain and change what the network computes.

    Use them together to attribute a change to the right mechanism:

      * weight drift high, BN drift low   → gradient updates. Tune the LR.
      * weight drift ~0, BN drift high    → the BatchNorm trap. Freeze the stats.
      * both ~0                           → genuinely frozen.
    """
    from .freezing import HEAD_GROUP, layer_groups

    groups = layer_groups(model, arch)
    current = model.state_dict()
    qualified: Dict[int, str] = {id(m): name for name, m in model.named_modules()}
    param_names = {name for name, _ in model.named_parameters()}

    out: Dict[str, float] = {}
    for gname, modules in groups.items():
        if gname == HEAD_GROUP:
            continue
        prefixes = [qualified[id(m)] for m in modules if id(m) in qualified]
        num = 0.0
        den = 0.0
        for key, tensor in current.items():
            if key in param_names or not key.endswith(("running_mean", "running_var")):
                continue
            if not any(key.startswith(p + ".") for p in prefixes):
                continue
            if key not in snapshot:
                continue
            before = snapshot[key].to(tensor.device).float()
            after = tensor.float()
            num += float((after - before).norm(2) ** 2)
            den += float(before.norm(2) ** 2)
        if den > 0:
            out[gname] = float(np.sqrt(num / den))
    return out


@torch.no_grad()
def feature_drift(
    model: nn.Module,
    reference_model: nn.Module,
    loader: DataLoader,
    arch: str = "resnet18",
    device: Optional[torch.device] = None,
    max_batches: int = 8,
) -> Dict[str, float]:
    """
    How differently does the backbone now *represent* the same images?

    Mean cosine distance between the reference (pre-trained) features and the
    current features, over the same inputs. This is the measurement that matters
    most, because weights can move a lot while the function they compute barely
    changes — and vice versa. Features are what the head consumes, so feature
    drift is the operational definition of "the backbone changed".

    Interpretation:
      * ~0.0–0.05 — the backbone is effectively unchanged (frozen, or a gentle
        fine-tune). Any accuracy change came from the head.
      * ~0.05–0.25 — genuine adaptation. Expected and desirable on a far domain.
      * >0.4 with accuracy at or below the frozen baseline — catastrophic
        forgetting. The features were rewritten and what replaced them is worse.

    Those bands are rules of thumb for the setups in this package, not universal
    constants — the point is the *comparison between your runs*, not the absolute value.
    """
    device = device or config.get_device()
    cur = as_feature_extractor(model, arch).to(device).eval()
    ref = as_feature_extractor(reference_model, arch).to(device).eval()

    sims: List[float] = []
    norm_ratios: List[float] = []
    for i, (inputs, _) in enumerate(loader):
        if i >= max_batches:
            break
        inputs = inputs.to(device)
        a = cur(inputs).flatten(1)
        b = ref(inputs).flatten(1)
        sims.append(float(torch.nn.functional.cosine_similarity(a, b, dim=1).mean()))
        norm_ratios.append(float((a.norm(dim=1) / (b.norm(dim=1) + 1e-8)).mean()))

    mean_sim = float(np.mean(sims)) if sims else 1.0
    return {
        "cosine_similarity": mean_sim,
        "cosine_distance": 1.0 - mean_sim,
        "norm_ratio": float(np.mean(norm_ratios)) if norm_ratios else 1.0,
    }


# ---------------------------------------------------------------------------
# Cost — "performance needs" is not only accuracy.
# ---------------------------------------------------------------------------
@torch.no_grad()
def inference_latency(
    model: nn.Module,
    image_size: int = 160,
    batch_size: int = 1,
    runs: int = 20,
    warmup: int = 5,
    device: Optional[torch.device] = None,
) -> Dict[str, float]:
    """
    Median forward-pass latency, after warmup runs.

    Median rather than mean, because the first timed passes on any accelerator are
    dominated by allocation and kernel compilation; one outlier would triple a
    mean. Warmup runs are discarded for the same reason.

    Worth stating in class: freezing changes *training* cost, not inference cost.
    A frozen-backbone model and a fully fine-tuned one of the same architecture
    have identical inference latency. If deployment cost is the constraint, the
    lever is a smaller architecture, not a different freezing strategy.
    """
    device = device or config.get_device()
    model.to(device).eval()
    x = torch.randn(batch_size, 3, image_size, image_size, device=device)

    for _ in range(warmup):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()

    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)

    return {
        "median_ms": float(np.median(times)),
        "p90_ms": float(np.percentile(times, 90)),
        "images_per_sec": batch_size / (float(np.median(times)) / 1000),
        "batch_size": batch_size,
    }


# ---------------------------------------------------------------------------
# Diagnosis — turn the numbers into the right fix.
# ---------------------------------------------------------------------------
def diagnose(
    history,
    baseline_acc: Optional[float] = None,
    drift: Optional[Dict[str, float]] = None,
) -> str:
    """
    Name the likely failure mode from a run's history.

    This is the "debug a bad run" workflow of the final notebook, encoded. It is a
    heuristic, not an oracle — it exists to give learners a *procedure* for a
    disappointing result instead of the usual response, which is to change three
    things at once and re-run.
    """
    if not history.val_acc:
        return "No epochs recorded — nothing to diagnose."

    final_val = history.val_acc[-1]
    best_val = history.best_val_acc
    gap = history.overfit_gap
    fdist = (drift or {}).get("cosine_distance")

    lines: List[str] = []
    lines.append(f"final val_acc={final_val:.3f}  best={best_val:.3f} (epoch {history.best_epoch + 1})")
    if baseline_acc is not None:
        delta = final_val - baseline_acc
        lines.append(f"vs frozen baseline {baseline_acc:.3f} → {delta:+.3f}")

    verdicts: List[str] = []

    if baseline_acc is not None and final_val < baseline_acc - 0.02:
        if fdist is not None and fdist > 0.4:
            verdicts.append(
                "CATASTROPHIC FORGETTING. Worse than the frozen baseline AND the backbone's "
                "features moved a long way. The updates overwrote useful pre-trained structure.\n"
                "  Fix: cut backbone_lr 10-100x, add warmup_epochs=1-2, or unfreeze gradually."
            )
        else:
            verdicts.append(
                "Underperforming the frozen baseline without large feature drift — more likely "
                "an optimisation problem than forgetting.\n"
                "  Fix: check the head LR, run more epochs, confirm the head was reinitialised."
            )

    if gap > 0.15:
        verdicts.append(
            f"OVERFITTING. train-val gap is {gap:.3f}. Trainable capacity exceeds what this "
            "dataset supports.\n"
            "  Fix: freeze more, enable augmentation, add early stopping, raise weight decay."
        )

    if best_val > final_val + 0.02:
        verdicts.append(
            f"PEAKED EARLY. Best epoch was {history.best_epoch + 1}, then it degraded by "
            f"{best_val - final_val:.3f}.\n"
            "  Fix: early stopping with restore_best=True — the good model existed, you trained past it."
        )

    if history.grad_norms and max(history.grad_norms) > 10 * (min(history.grad_norms) + 1e-8):
        verdicts.append(
            f"UNSTABLE GRADIENTS. Norm ranged {min(history.grad_norms):.2f} → "
            f"{max(history.grad_norms):.2f}.\n"
            "  Fix: warmup, gradient clipping, or a lower LR."
        )

    if not verdicts:
        verdicts.append("Nothing pathological detected. Curves look healthy.")

    return "\n".join(lines + [""] + verdicts)


def compare_results(results: Dict[str, EvalResult]) -> str:
    """Side-by-side table of named EvalResults — the notebook comparison output."""
    lines = [f"{'strategy':<28}{'accuracy':>10}{'loss':>10}"]
    lines.append("-" * 48)
    for name, r in results.items():
        lines.append(f"{name:<28}{r.accuracy:>10.4f}{r.loss:>10.4f}")
    return "\n".join(lines)
