"""
pipeline.py — one run, end to end, with a trace of every decision it made.
==========================================================================

WHY
---
By the end of the session a learner should be able to say: *"a transfer-learning
run is a small number of decisions, and here they are."* This module is that
sentence as code. `TransferLearningRun` takes a `RunConfig`, executes it, and
returns a `RunTrace` — a record of what was frozen, at what learning rates, for
how long, how far the backbone drifted, and what came out.

The trace exists because the alternative is worse. When a comparison surprises
you, "what exactly did that run do?" has to be answerable *after* the fact, from
a stored object, not by re-reading the cell you have since edited.

WHAT / HOW
----------
    run = TransferLearningRun(RunConfig(name="frozen", trainable="head"))
    trace = run.execute()
    print(trace.show())
    trace.save("data/results/frozen.json")

Every field of the trace is JSON-serialisable, which is what makes
`data/results/*.json` the single source of truth for every number quoted in the
notebooks, slides and teaching docs.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn

from . import config, data, evaluate, features, freezing, models, safeguards, train
from .config import RunConfig


# ---------------------------------------------------------------------------
# The trace
# ---------------------------------------------------------------------------
@dataclass
class RunTrace:
    """Everything that happened in one run — the glass box."""

    config: Dict[str, Any]
    environment: Dict[str, Any]
    dataset: Dict[str, Any]
    trainable_groups: List[str] = field(default_factory=list)
    param_summary: Dict[str, Any] = field(default_factory=dict)
    lr_groups: Dict[str, float] = field(default_factory=dict)
    history: Dict[str, Any] = field(default_factory=dict)
    evaluation: Dict[str, Any] = field(default_factory=dict)
    weight_drift: Dict[str, float] = field(default_factory=dict)
    bn_stat_drift: Dict[str, float] = field(default_factory=dict)
    feature_drift: Dict[str, float] = field(default_factory=dict)
    latency: Dict[str, float] = field(default_factory=dict)
    wall_time: float = 0.0

    @property
    def val_acc(self) -> float:
        return float(self.evaluation.get("accuracy", 0.0))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "config": self.config,
            "environment": self.environment,
            "dataset": self.dataset,
            "trainable_groups": self.trainable_groups,
            "param_summary": self.param_summary,
            "lr_groups": self.lr_groups,
            "history": self.history,
            "evaluation": self.evaluation,
            "weight_drift": self.weight_drift,
            "bn_stat_drift": self.bn_stat_drift,
            "feature_drift": self.feature_drift,
            "latency": self.latency,
            "wall_time": self.wall_time,
        }

    def save(self, path: str) -> str:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w") as fh:
            json.dump(self.to_dict(), fh, indent=2)
        return path

    @staticmethod
    def load(path: str) -> "RunTrace":
        with open(path) as fh:
            blob = json.load(fh)
        return RunTrace(**blob)

    def show(self) -> str:
        """Human-readable summary. Printed at the end of every notebook run."""
        cfg = self.config
        ps = self.param_summary
        lines = [
            "=" * 72,
            f"RUN: {cfg.get('name')}",
            "=" * 72,
            f"dataset   : {self.dataset.get('name')} [{self.dataset.get('domain')} domain]  "
            f"train={self.dataset.get('n_train')} val={self.dataset.get('n_val')} "
            f"classes={self.dataset.get('n_classes')}",
            f"model     : {cfg.get('arch')}  pretrained={cfg.get('pretrained')}",
            "",
            f"DECISION 1 — what to freeze : trainable={cfg.get('trainable')!r} "
            f"→ groups {self.trainable_groups}",
            f"              {ps.get('trainable', 0):,} of {ps.get('total', 0):,} params trainable "
            f"({ps.get('trainable_pct', 0):.1f}%)",
            f"DECISION 2 — learning rates : "
            + ", ".join(f"{k}={v:.1e}" for k, v in self.lr_groups.items()),
            f"DECISION 3 — safeguards     : warmup={cfg.get('warmup_epochs')} "
            f"sched={cfg.get('scheduler')} patience={cfg.get('patience')} "
            f"bn_frozen={cfg.get('freeze_bn_stats')} clip={cfg.get('grad_clip')}",
            "",
            f"RESULT    : val_acc={self.evaluation.get('accuracy', 0):.4f}  "
            f"best_epoch={self.history.get('best_epoch', -1) + 1}  "
            f"overfit_gap={self.history.get('overfit_gap', 0):+.3f}",
            f"COST      : {self.wall_time:.1f}s total, "
            f"{self.history.get('total_time', 0) / max(1, len(self.history.get('val_acc', [1]))):.1f}s/epoch",
        ]
        if self.feature_drift:
            lines.append(
                f"DRIFT     : feature cosine distance = {self.feature_drift.get('cosine_distance', 0):.4f}"
            )
        if self.weight_drift:
            drift_str = "  ".join(f"{k}={v:.4f}" for k, v in self.weight_drift.items())
            lines.append(f"            weights: {drift_str}")
        if self.bn_stat_drift:
            bn_str = "  ".join(f"{k}={v:.4f}" for k, v in self.bn_stat_drift.items())
            lines.append(f"            BN stats: {bn_str}")
        lines.append("=" * 72)
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------
class TransferLearningRun:
    """
    One configured transfer-learning experiment.

    Deliberately thin: it wires together `data`, `models`, `freezing`, `train` and
    `evaluate` without adding logic of its own. Every interesting decision lives
    in the module that owns it, so learners can read this class as a table of
    contents for the package.
    """

    def __init__(
        self,
        cfg: RunConfig,
        bundle: Optional[data.DatasetBundle] = None,
        unfreeze_schedule: Optional[Dict[int, str]] = None,
        measure_drift: bool = True,
        verbose: bool = True,
    ):
        self.cfg = cfg
        self.bundle = bundle
        self.unfreeze_schedule = unfreeze_schedule
        self.measure_drift = measure_drift
        self.verbose = verbose
        self.model: Optional[nn.Module] = None
        self.history: Optional[train.History] = None
        self.trace: Optional[RunTrace] = None

    def execute(self) -> RunTrace:
        import time

        t_start = time.time()
        cfg = self.cfg
        config.set_seed(cfg.seed)

        # --- data ------------------------------------------------------------
        if self.bundle is None:
            self.bundle = data.load_dataset(
                cfg.dataset,
                image_size=cfg.image_size,
                augment=cfg.augment,
                train_subset=cfg.train_subset,
                val_subset=cfg.val_subset,
                seed=cfg.seed,
            )
        bundle = self.bundle
        train_loader, val_loader = data.get_dataloaders(
            bundle, cfg.batch_size, cfg.num_workers, cfg.seed
        )
        if self.verbose:
            print(bundle.describe())

        # --- model -----------------------------------------------------------
        model = models.build_model(cfg.arch, bundle.num_classes, cfg.pretrained, seed=cfg.seed)
        reference = models.clone_model(model) if self.measure_drift else None
        snapshot = models.snapshot_backbone(model) if self.measure_drift else None

        # --- DECISION 1: what to freeze --------------------------------------
        unfreezer = None
        if self.unfreeze_schedule:
            unfreezer = freezing.GradualUnfreezer(
                model, self.unfreeze_schedule, cfg.arch, cfg.freeze_bn_stats
            )
            unfreezer.step(0)
            trainable = list(unfreezer.current_trainable)
        else:
            trainable = freezing.set_trainable(model, cfg.trainable, cfg.arch, cfg.freeze_bn_stats)

        summary = models.trainable_summary(model)
        if self.verbose:
            print(f"trainable groups: {trainable}")
            print(f"params: {summary}")

        # --- DECISION 2: learning rates --------------------------------------
        groups = freezing.param_groups(
            model, cfg.head_lr, cfg.backbone_lr, cfg.arch,
            cfg.extra.get("layer_decay"), cfg.weight_decay,
        )
        lr_groups = {g["name"]: g["lr"] for g in groups}

        # --- train -----------------------------------------------------------
        history = train.train_model(
            model, train_loader, val_loader, cfg, unfreezer=unfreezer, verbose=self.verbose
        )

        # --- evaluate --------------------------------------------------------
        result = evaluate.evaluate(model, val_loader, bundle.classes)

        wdrift: Dict[str, float] = {}
        bndrift: Dict[str, float] = {}
        fdrift: Dict[str, float] = {}
        if self.measure_drift and reference is not None and snapshot is not None:
            wdrift = evaluate.weight_drift(model, snapshot, cfg.arch)
            bndrift = evaluate.bn_stat_drift(model, snapshot, cfg.arch)
            fdrift = evaluate.feature_drift(model, reference, val_loader, cfg.arch)

        latency = evaluate.inference_latency(model, cfg.image_size, batch_size=1, runs=10)

        self.model = model
        self.history = history
        self.trace = RunTrace(
            config=cfg.to_dict(),
            environment=config.describe_environment(),
            dataset={
                "key": bundle.spec.key,
                "name": bundle.spec.name,
                "domain": bundle.spec.domain,
                "n_train": len(bundle.train),
                "n_val": len(bundle.val),
                "n_classes": bundle.num_classes,
                "classes": bundle.classes,
                "image_size": bundle.image_size,
            },
            trainable_groups=trainable,
            param_summary={
                "total": summary.total,
                "trainable": summary.trainable,
                "frozen": summary.frozen,
                "trainable_pct": summary.trainable_pct,
            },
            lr_groups=lr_groups,
            history=history.to_dict(),
            evaluation=result.to_dict(),
            weight_drift=wdrift,
            bn_stat_drift=bndrift,
            feature_drift=fdrift,
            latency=latency,
            wall_time=time.time() - t_start,
        )
        if self.verbose:
            print(self.trace.show())
        return self.trace


# ---------------------------------------------------------------------------
# The fast path — frozen backbone via cached features.
# ---------------------------------------------------------------------------
def linear_probe(
    dataset: str = "hymenoptera",
    arch: str = "resnet18",
    image_size: Optional[int] = None,
    epochs: int = 60,
    lr: float = 1e-2,
    train_subset: Optional[int] = None,
    val_subset: Optional[int] = None,
    pretrained: bool = True,
    seed: int = config.DEFAULT_SEED,
    cache: Optional[features.FeatureCache] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Frozen backbone + linear head, computed the fast way.

    Equivalent to `TransferLearningRun(trainable="head", augment=False)` but with
    the backbone run exactly once instead of once per epoch. Returns the head, the
    history, the separability statistics, and the elapsed time.

    Note `augment=False`: caching and random augmentation are incompatible (see
    `features.py`). That is the price of the fast path, and it is stated in the
    return value so a comparison never quietly attributes the difference to
    freezing when it was really augmentation.
    """
    import time

    t0 = time.time()
    config.set_seed(seed)
    cache = cache or features.FeatureCache()

    bundle = data.load_dataset(
        dataset, image_size=image_size, augment=False,
        train_subset=train_subset, val_subset=val_subset, seed=seed,
    )
    train_loader, val_loader = data.get_dataloaders(bundle, 64, 0, seed, shuffle_train=False)
    model = models.build_model(arch, bundle.num_classes, pretrained, seed=seed)

    key = dict(dataset=dataset, arch=arch, image_size=bundle.image_size, pretrained=pretrained)
    ftr, ltr = cache.get_or_extract(model, train_loader, split="train", verbose=verbose, **key)
    fva, lva = cache.get_or_extract(model, val_loader, split="val", verbose=verbose, **key)

    sep = features.feature_separability(ftr, ltr)
    head, history = train.train_linear_probe(
        ftr, ltr, fva, lva, bundle.num_classes, epochs=epochs, lr=lr, seed=seed, verbose=verbose
    )

    elapsed = time.time() - t0
    if verbose:
        print(
            f"\nlinear probe [{dataset} / {arch}]: val_acc={history.best_val_acc:.4f} "
            f"in {elapsed:.1f}s  (no-training nearest-centroid baseline: "
            f"{sep['nearest_centroid_acc']:.4f})"
        )
    return {
        "head": head,
        "history": history,
        "separability": sep,
        "bundle": bundle,
        "val_acc": history.best_val_acc,
        "elapsed": elapsed,
        "augmented": False,
    }
