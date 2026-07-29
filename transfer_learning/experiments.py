"""
experiments.py — the comparisons that carry the session's argument.
===================================================================

WHY
---
Nothing in this session is asserted; everything is compared. "Freeze the
backbone" is a rule of thumb until you run the alternative on the same data with
the same schedule and see the difference. This module packages the three
comparisons the agenda needs:

1. `compare_strategies()` — scratch vs frozen vs partial vs full, on one dataset.
   Answers *"is transfer learning worth it, and how much should I unfreeze?"*
2. `compare_learning_rates()` — full fine-tuning across backbone LRs.
   Produces the catastrophic-forgetting curve: the same unfrozen model at 1e-3
   and at 1e-5 are different species.
3. `compare_domains()` — the same strategy on a near and a far dataset.
   Answers *"why can't I just always freeze?"*

"What happens if you get this wrong?" A comparison where more than one thing
changed proves nothing. Every function here holds seed, data, architecture,
epochs and batch size fixed and varies exactly one axis. That discipline is
itself part of what the session teaches.

WHAT / HOW
----------
Each function returns a list of `RunTrace`s plus a printable table. Results can
be saved to `data/results/` and re-loaded, so the numbers in the notebooks and
teaching docs never need a live GPU to display.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import config, data, evaluate, pipeline
from .config import RunConfig
from .pipeline import RunTrace, TransferLearningRun

DEFAULT_RESULTS_DIR = os.environ.get("TL_RESULTS_DIR", "data/results")


# ---------------------------------------------------------------------------
# Presentation
# ---------------------------------------------------------------------------
def comparison_table(traces: Sequence[RunTrace], baseline: Optional[str] = None) -> str:
    """Aligned table of runs. The output learners read to draw their conclusion."""
    rows = []
    base_acc = None
    if baseline:
        for t in traces:
            if t.config.get("name") == baseline:
                base_acc = t.val_acc
    header = (
        f"{'run':<24}{'trainable':<12}{'params':>12}{'val_acc':>10}"
        f"{'vs base':>9}{'drift':>8}{'time':>8}"
    )
    rows.append(header)
    rows.append("-" * len(header))
    for t in traces:
        pct = t.param_summary.get("trainable_pct", 0)
        delta = f"{t.val_acc - base_acc:+.3f}" if base_acc is not None else "—"
        drift = t.feature_drift.get("cosine_distance")
        rows.append(
            f"{t.config.get('name', '?'):<24}"
            f"{str(t.config.get('trainable')):<12}"
            f"{pct:>11.1f}%"
            f"{t.val_acc:>10.4f}"
            f"{delta:>9}"
            f"{(f'{drift:.3f}' if drift is not None else '—'):>8}"
            f"{t.wall_time:>7.0f}s"
        )
    return "\n".join(rows)


def save_traces(traces: Sequence[RunTrace], name: str, results_dir: str = DEFAULT_RESULTS_DIR) -> str:
    """Write a comparison to disk so docs can quote it without re-running."""
    os.makedirs(results_dir, exist_ok=True)
    path = os.path.join(results_dir, f"{name}.json")
    with open(path, "w") as fh:
        json.dump(
            {
                "name": name,
                "environment": config.describe_environment(),
                "runs": [t.to_dict() for t in traces],
            },
            fh,
            indent=2,
        )
    return path


def load_traces(name: str, results_dir: str = DEFAULT_RESULTS_DIR) -> List[RunTrace]:
    path = os.path.join(results_dir, f"{name}.json")
    with open(path) as fh:
        blob = json.load(fh)
    return [RunTrace(**r) for r in blob["runs"]]


# ---------------------------------------------------------------------------
# 1. Strategy comparison — the session's headline experiment.
# ---------------------------------------------------------------------------
DEFAULT_STRATEGIES: List[Tuple[str, Dict[str, Any]]] = [
    # name              overrides
    ("scratch",         {"pretrained": False, "trainable": "all", "head_lr": 1e-3, "backbone_lr": 1e-3}),
    ("frozen (head)",   {"pretrained": True,  "trainable": "head", "head_lr": 1e-3}),
    ("partial (layer4+)", {"pretrained": True, "trainable": "layer4+", "head_lr": 1e-3, "backbone_lr": 1e-4}),
    ("full (naive LR)", {"pretrained": True,  "trainable": "all", "head_lr": 1e-3, "backbone_lr": 1e-3}),
    ("full (safe LR)",  {"pretrained": True,  "trainable": "all", "head_lr": 1e-3, "backbone_lr": 1e-5,
                         "warmup_epochs": 1}),
]


def compare_strategies(
    dataset: str = "hymenoptera",
    base: Optional[RunConfig] = None,
    strategies: Optional[Sequence[Tuple[str, Dict[str, Any]]]] = None,
    verbose: bool = True,
) -> List[RunTrace]:
    """
    Run several freezing strategies on identical data and report side by side.

    Everything except the strategy is held fixed — same seed, same dataset object,
    same epochs, same batch size, same architecture. The dataset is loaded **once**
    and shared, which removes even the possibility that two runs saw different
    augmentation draws or a different train/val split.

    `"full (naive LR)"` is in the default list on purpose. It is the run that is
    supposed to look bad: an unfrozen backbone at the head's learning rate. Seeing
    it lose to the frozen baseline is the moment the safeguards stop being a list
    of tips and start being obviously necessary.
    """
    base = base or RunConfig(dataset=dataset, epochs=6, batch_size=32, patience=None)
    strategies = strategies or DEFAULT_STRATEGIES

    bundle = data.load_dataset(
        dataset,
        image_size=base.image_size,
        augment=base.augment,
        train_subset=base.train_subset,
        val_subset=base.val_subset,
        seed=base.seed,
    )
    if verbose:
        print(bundle.describe())
        print(f"  domain note: {bundle.spec.teaching_note}\n")

    traces: List[RunTrace] = []
    for name, overrides in strategies:
        cfg = base.replace(name=name, dataset=dataset, **overrides)
        if verbose:
            print(f"\n{'─' * 72}\n▶ {cfg.summary()}\n{'─' * 72}")
        run = TransferLearningRun(cfg, bundle=bundle, verbose=verbose)
        traces.append(run.execute())

    if verbose:
        print("\n" + comparison_table(traces, baseline="frozen (head)"))
    return traces


# ---------------------------------------------------------------------------
# 2. Learning-rate sweep — catastrophic forgetting, made a curve.
# ---------------------------------------------------------------------------
def compare_learning_rates(
    dataset: str = "eurosat",
    backbone_lrs: Sequence[float] = (1e-3, 1e-4, 1e-5, 1e-6),
    base: Optional[RunConfig] = None,
    verbose: bool = True,
) -> List[RunTrace]:
    """
    Fully unfreeze the backbone and vary ONLY its learning rate.

    This isolates the single decision that most often turns fine-tuning from a win
    into a loss. Every run here has identical trainable parameters — the only
    difference is step size. If the resulting accuracies span tens of points, then
    "should I fine-tune?" was never the real question; "at what learning rate?"
    was.

    Watch the feature-drift column alongside accuracy. The failing runs are not
    failing because they learned too little; they are failing because they moved
    the backbone too far.
    """
    base = base or RunConfig(dataset=dataset, epochs=6, trainable="all", head_lr=1e-3, patience=None)

    bundle = data.load_dataset(
        dataset, image_size=base.image_size, augment=base.augment,
        train_subset=base.train_subset, val_subset=base.val_subset, seed=base.seed,
    )
    if verbose:
        print(bundle.describe(), "\n")

    traces: List[RunTrace] = []
    for lr in backbone_lrs:
        cfg = base.replace(name=f"backbone_lr={lr:g}", dataset=dataset, trainable="all", backbone_lr=lr)
        if verbose:
            print(f"\n{'─' * 72}\n▶ {cfg.summary()}\n{'─' * 72}")
        traces.append(TransferLearningRun(cfg, bundle=bundle, verbose=verbose).execute())

    if verbose:
        print("\n" + comparison_table(traces))
    return traces


# ---------------------------------------------------------------------------
# 3. Domain comparison — why one rule cannot cover both datasets.
# ---------------------------------------------------------------------------
def compare_domains(
    datasets: Sequence[str] = ("hymenoptera", "eurosat"),
    arch: str = "resnet18",
    train_subset: Optional[int] = 100,
    verbose: bool = True,
) -> Dict[str, Dict[str, Any]]:
    """
    Measure how *ready* a frozen ImageNet backbone already is for each dataset —
    before any training at all.

    Uses `features.feature_separability`: the nearest-centroid accuracy on frozen
    features requires zero gradient steps. A high value means the pre-trained
    representation already separates your classes and a linear head will finish
    the job. A low value means the features do not encode what distinguishes your
    classes, and no head, however well trained, can recover information that is
    not in its input.

    This is the cheapest diagnostic in the whole package: 30 seconds, no training,
    and it tells you which half of the decision matrix you are in.
    """
    out: Dict[str, Dict[str, Any]] = {}
    for ds in datasets:
        if verbose:
            print(f"\n▶ {ds}")
        res = pipeline.linear_probe(
            ds, arch=arch, epochs=60, train_subset=train_subset, verbose=verbose
        )
        out[ds] = {
            "domain": res["bundle"].spec.domain,
            "probe_val_acc": res["val_acc"],
            "nearest_centroid_acc": res["separability"]["nearest_centroid_acc"],
            "chance": res["separability"]["chance"],
            "lift_over_chance": res["separability"]["lift_over_chance"],
            "n_classes": res["bundle"].num_classes,
            "elapsed": res["elapsed"],
        }

    if verbose:
        print(f"\n{'dataset':<16}{'domain':<8}{'chance':>9}{'centroid':>10}{'probe':>9}{'lift':>9}")
        print("-" * 61)
        for ds, r in out.items():
            print(
                f"{ds:<16}{r['domain']:<8}{r['chance']:>9.3f}"
                f"{r['nearest_centroid_acc']:>10.3f}{r['probe_val_acc']:>9.3f}"
                f"{r['lift_over_chance']:>9.3f}"
            )
        print(
            "\nRead 'lift' as: of the distance between guessing and perfect, how much do\n"
            "the frozen features already cover with ZERO training? Compare accuracy only\n"
            "against chance — 83% on 10 classes is a stronger result than 83% on 2.\n"
            "But the decisive number is not here: it is the HEADROOM, how much accuracy\n"
            "unfreezing adds on top of this. Run compare_strategies() for that."
        )
    return out


# ---------------------------------------------------------------------------
# 4. Data-size sweep — the other axis of the decision matrix.
# ---------------------------------------------------------------------------
def compare_data_sizes(
    dataset: str = "eurosat",
    sizes: Sequence[int] = (10, 25, 50, 100, 200),
    arch: str = "resnet18",
    verbose: bool = True,
) -> List[Dict[str, Any]]:
    """
    Frozen-backbone accuracy as a function of images per class.

    The curve is the argument for the "how much data?" axis: with very few images
    the frozen backbone is not merely acceptable, it is the only thing that works,
    because there is not enough signal to fine-tune millions of parameters
    responsibly. As data grows, the frozen ceiling stops moving while the case for
    unfreezing gets stronger.

    Uses the cached-feature fast path, so the whole sweep runs in well under a
    minute even on a CPU.
    """
    rows: List[Dict[str, Any]] = []
    for n in sizes:
        res = pipeline.linear_probe(dataset, arch=arch, epochs=60, train_subset=n, verbose=False)
        rows.append(
            {
                "images_per_class": n,
                "n_train": len(res["bundle"].train),
                "val_acc": res["val_acc"],
                "centroid_acc": res["separability"]["nearest_centroid_acc"],
            }
        )
        if verbose:
            print(f"  {n:>4} imgs/class → frozen val_acc={res['val_acc']:.4f}")
    return rows
