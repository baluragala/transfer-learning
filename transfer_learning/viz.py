"""
viz.py — plots that make the decisions visible.
===============================================

WHY
---
Two of this session's central claims are far more convincing as pictures than as
numbers: that a frozen ImageNet backbone *already* clusters your classes before
any training (`plot_feature_space`), and that an unfrozen backbone at the wrong
learning rate collapses (`plot_strategy_comparison`). Everything here exists to
serve one of those arguments — there are no decorative plots.

WHAT / HOW
----------
Matplotlib only, no seaborn, no style sheets — so the plots render identically in
Colab, JupyterLab and a saved PNG with no extra dependencies. Every function
returns its Figure so a notebook can save it, and a colour-blind-safe palette is
used throughout because these figures end up on slides.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np

# Okabe–Ito: distinguishable under the common forms of colour blindness.
PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#F0E442"]
FROZEN_COLOR = "#94a3b8"
TRAINABLE_COLOR = "#D55E00"


def _plt():
    import matplotlib.pyplot as plt

    return plt


# ---------------------------------------------------------------------------
# Training curves
# ---------------------------------------------------------------------------
def plot_history(history, title: str = "Training history", baseline: Optional[float] = None):
    """
    Loss, accuracy and gradient norm for one run.

    The gradient-norm panel is the one people skip and shouldn't: a spike in the
    first epoch is the visual signature of a random head firing large gradients
    into an unfrozen backbone — the mechanism of catastrophic forgetting, caught
    before it shows up in the accuracy curve.
    """
    plt = _plt()
    epochs = range(1, len(history.train_loss) + 1)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].plot(epochs, history.train_loss, "o-", color=PALETTE[0], label="train")
    axes[0].plot(epochs, history.val_loss, "s-", color=PALETTE[1], label="val")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("epoch")
    axes[0].legend()

    axes[1].plot(epochs, history.train_acc, "o-", color=PALETTE[0], label="train")
    axes[1].plot(epochs, history.val_acc, "s-", color=PALETTE[1], label="val")
    if baseline is not None:
        axes[1].axhline(baseline, ls="--", color=FROZEN_COLOR, label=f"frozen baseline ({baseline:.3f})")
    if history.best_epoch >= 0:
        axes[1].axvline(history.best_epoch + 1, ls=":", color=PALETTE[2], alpha=0.8, label="best epoch")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylim(0, 1.02)
    axes[1].legend(fontsize=8)

    axes[2].plot(epochs, history.grad_norms, "o-", color=PALETTE[3])
    axes[2].set_title("Mean gradient norm")
    axes[2].set_xlabel("epoch")
    axes[2].set_yscale("log")

    for ax in axes:
        ax.grid(alpha=0.3)
    fig.suptitle(title, fontsize=13, weight="bold")
    fig.tight_layout()
    return fig


def plot_histories(histories: Dict[str, Any], title: str = "Strategy comparison", metric: str = "val_acc"):
    """Overlay several runs' validation curves — the four-strategy money shot."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, (name, h) in enumerate(histories.items()):
        values = getattr(h, metric)
        ax.plot(range(1, len(values) + 1), values, "o-", color=PALETTE[i % len(PALETTE)], label=name)
    ax.set_xlabel("epoch")
    ax.set_ylabel(metric)
    ax.set_title(title, fontsize=13, weight="bold")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Strategy comparison
# ---------------------------------------------------------------------------
def plot_strategy_comparison(traces: Sequence, baseline_name: Optional[str] = "frozen (head)"):
    """
    Accuracy, trainable-parameter share, feature drift and time — one figure.

    Placing accuracy next to drift is the entire argument of notebook 05: the run
    with the most trainable parameters and the largest drift is *not* the most
    accurate one. Shown separately, those two facts are trivia; shown together,
    they are a causal story.
    """
    plt = _plt()
    names = [t.config.get("name", f"run{i}") for i, t in enumerate(traces)]
    accs = [t.val_acc for t in traces]
    pcts = [t.param_summary.get("trainable_pct", 0) for t in traces]
    drifts = [t.feature_drift.get("cosine_distance", 0.0) for t in traces]
    times = [t.wall_time for t in traces]

    base = None
    for t in traces:
        if t.config.get("name") == baseline_name:
            base = t.val_acc

    fig, axes = plt.subplots(1, 4, figsize=(18, 4.5))
    x = np.arange(len(names))

    colors = [PALETTE[1] if base is not None and a < base else PALETTE[2] for a in accs]
    axes[0].bar(x, accs, color=colors)
    if base is not None:
        axes[0].axhline(base, ls="--", color=FROZEN_COLOR, label=f"frozen baseline")
        axes[0].legend(fontsize=8)
    axes[0].set_title("Validation accuracy")
    axes[0].set_ylim(0, 1.05)

    axes[1].bar(x, pcts, color=PALETTE[0])
    axes[1].set_title("Trainable parameters (%)")

    axes[2].bar(x, drifts, color=PALETTE[3])
    axes[2].set_title("Feature drift (cosine distance)")

    axes[3].bar(x, times, color=PALETTE[4])
    axes[3].set_title("Wall-clock time (s)")

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=30, ha="right", fontsize=8)
        ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    return fig


def plot_lr_sweep(traces: Sequence, baseline: Optional[float] = None):
    """
    Accuracy and feature drift against backbone learning rate.

    The two curves move in opposite directions, and where they cross is the
    practical answer to "how low should the backbone LR be?".
    """
    plt = _plt()
    lrs = []
    for t in traces:
        lr = t.config.get("backbone_lr") or t.config.get("head_lr")
        lrs.append(lr)
    accs = [t.val_acc for t in traces]
    drifts = [t.feature_drift.get("cosine_distance", 0.0) for t in traces]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.semilogx(lrs, accs, "o-", color=PALETTE[0], label="val accuracy", lw=2)
    if baseline is not None:
        ax.axhline(baseline, ls="--", color=FROZEN_COLOR, label=f"frozen baseline ({baseline:.3f})")
    ax.set_xlabel("backbone learning rate")
    ax.set_ylabel("validation accuracy")
    ax.grid(alpha=0.3)

    ax2 = ax.twinx()
    ax2.semilogx(lrs, drifts, "s--", color=PALETTE[1], label="feature drift", alpha=0.8)
    ax2.set_ylabel("feature drift (cosine distance)", color=PALETTE[1])

    lines = ax.get_lines() + ax2.get_lines()
    ax.legend(lines, [l.get_label() for l in lines], loc="best", fontsize=9)
    ax.set_title("Backbone learning rate decides everything", fontsize=13, weight="bold")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Feature space
# ---------------------------------------------------------------------------
def plot_feature_space(
    features_2d: np.ndarray,
    labels,
    classes: Sequence[str],
    title: str = "Frozen backbone features (PCA)",
    ax=None,
):
    """
    2D PCA of frozen features, coloured by true class — *before any training*.

    On a near-domain dataset the classes are already visibly separated, which is
    the whole reason a linear head suffices. On a far-domain dataset they overlap,
    which is the whole reason it does not. Show these two side by side and the
    decision matrix stops needing justification.
    """
    plt = _plt()
    created = ax is None
    if created:
        _, ax = plt.subplots(figsize=(6, 5))
    labels = np.asarray(labels)
    for i, name in enumerate(classes):
        mask = labels == i
        ax.scatter(
            features_2d[mask, 0], features_2d[mask, 1],
            s=14, alpha=0.7, color=PALETTE[i % len(PALETTE)], label=name,
        )
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.grid(alpha=0.3)
    if len(classes) <= 6:
        ax.legend(fontsize=8)
    return ax.figure


def plot_feature_space_pair(before_2d, after_2d, labels, classes, titles=("before", "after")):
    """Same images, features before and after fine-tuning — forgetting, seen."""
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    plot_feature_space(before_2d, labels, classes, titles[0], ax=axes[0])
    plot_feature_space(after_2d, labels, classes, titles[1], ax=axes[1])
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Frozen / trainable stack — the diagram revisited in every notebook.
# ---------------------------------------------------------------------------
def plot_freeze_diagram(trainable_groups: Sequence[str], all_groups: Sequence[str], title: str = ""):
    """
    The network drawn as a stack, frozen parts grey, trainable parts orange.

    This is the visual anchor for the whole session — the equivalent of the RAG
    package's pipeline diagram. Draw it after every freezing decision so the
    string `"layer4+"` always has a picture attached to it.
    """
    plt = _plt()
    fig, ax = plt.subplots(figsize=(3.6, 5.2))
    n = len(all_groups)
    for i, name in enumerate(reversed(list(all_groups))):
        y = i
        is_trainable = name in trainable_groups
        ax.add_patch(
            plt.Rectangle(
                (0, y), 1, 0.82,
                facecolor=TRAINABLE_COLOR if is_trainable else FROZEN_COLOR,
                edgecolor="white", lw=2,
            )
        )
        ax.text(
            0.5, y + 0.41,
            f"{name}  {'🔥' if is_trainable else '❄️'}",
            ha="center", va="center", color="white", fontsize=11, weight="bold",
        )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, n)
    ax.axis("off")
    ax.set_title(title or "🔥 trainable   ❄️ frozen", fontsize=11, weight="bold", pad=12)
    ax.text(0.5, -0.35, "input ↑", ha="center", fontsize=9, color="#64748b")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Confusion matrix & samples
# ---------------------------------------------------------------------------
def plot_confusion(confusion: np.ndarray, classes: Sequence[str], title: str = "Confusion matrix", normalize: bool = True):
    """Where the errors actually are — the per-class story behind one number."""
    plt = _plt()
    cm = np.asarray(confusion, dtype=float)
    if normalize:
        cm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(1.1 * len(classes) + 2.5, 1.0 * len(classes) + 2))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1 if normalize else None)
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(classes, fontsize=8)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    thresh = cm.max() / 2 if cm.size else 0.5
    if len(classes) <= 12:
        for i in range(len(classes)):
            for j in range(len(classes)):
                ax.text(
                    j, i, f"{cm[i, j]:.2f}" if normalize else int(cm[i, j]),
                    ha="center", va="center", fontsize=7,
                    color="white" if cm[i, j] > thresh else "black",
                )
    fig.colorbar(im, ax=ax, fraction=0.046)
    ax.set_title(title, fontsize=12, weight="bold")
    fig.tight_layout()
    return fig


def plot_samples(dataset, classes: Sequence[str], n: int = 8, title: str = "Sample images", seed: int = 0):
    """Look at the data before modelling it — the step everyone skips."""
    import random

    from .data import denormalize

    plt = _plt()
    rng = random.Random(seed)
    idxs = rng.sample(range(len(dataset)), min(n, len(dataset)))
    cols = min(n, 4)
    rows = (len(idxs) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3.1 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax, idx in zip(axes, idxs):
        img, label = dataset[idx]
        ax.imshow(denormalize(img))
        ax.set_title(classes[label], fontsize=10)
        ax.axis("off")
    for ax in axes[len(idxs):]:
        ax.axis("off")
    fig.suptitle(title, fontsize=13, weight="bold")
    fig.tight_layout()
    return fig


def plot_data_size_curve(rows: Sequence[Dict[str, Any]], title: str = "Frozen backbone vs dataset size"):
    """Accuracy against images-per-class — the 'how much data?' axis, drawn."""
    plt = _plt()
    sizes = [r["images_per_class"] for r in rows]
    accs = [r["val_acc"] for r in rows]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(sizes, accs, "o-", color=PALETTE[0], lw=2)
    ax.set_xlabel("training images per class")
    ax.set_ylabel("validation accuracy (frozen backbone)")
    ax.set_xscale("log")
    ax.grid(alpha=0.3)
    ax.set_title(title, fontsize=12, weight="bold")
    fig.tight_layout()
    return fig
