"""
features.py — treating a frozen backbone as what it really is: a preprocessor.
==============================================================================

WHY
---
When you freeze a backbone, it stops being part of the model you are training.
It never receives a gradient, its weights never change, and therefore **its
output for a given image is the same in epoch 1 and epoch 30**. Recomputing it
every epoch is pure waste.

Extract those features once, cache them, and train the head on the cached
vectors. Two things follow:

1. **Speed.** Partial retraining goes from minutes to seconds, which is what
   makes a genuine four-way strategy comparison fit inside a live 60-minute
   block on a laptop CPU.
2. **Clarity.** It makes the conceptual claim concrete: with a frozen backbone,
   "deep learning" has collapsed into *logistic regression on 512 numbers*. That
   reframing is why learners stop being surprised that it trains in seconds and
   start asking the right question — is a linear boundary in this feature space
   good enough for my task?

"What happens if you get this wrong?" One trap: caching features computed with
**augmentation on**. Augmentation is random per epoch, so caching it freezes one
arbitrary crop per image and you lose the regularisation entirely. `extract_features`
therefore warns when handed an augmented loader. The honest trade-off is that
feature caching and augmentation are mutually exclusive — with a frozen backbone
and a small dataset, that is usually a fine price, but it should be a decision,
not an accident.

WHAT / HOW
----------
* `extract_features()` — run the backbone in eval mode under `no_grad`, return
  an (N, D) tensor plus labels.
* `FeatureCache` — features keyed by (dataset, arch, split, image_size), saved
  to disk so a re-run of the notebook is instant.
* `feature_separability()` — how linearly separable the classes already are
  *before* any training. This predicts, in one number, whether a frozen backbone
  will be enough. That is the near/far domain story, measured rather than asserted.
"""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from . import config
from .models import ARCHITECTURES, head_attr

DEFAULT_FEATURE_DIR = os.environ.get("TL_FEATURE_DIR", "data/cache/features")


# ---------------------------------------------------------------------------
# Turning a classifier into a feature extractor
# ---------------------------------------------------------------------------
def as_feature_extractor(model: nn.Module, arch: str = "resnet18") -> nn.Module:
    """
    Return `model` with its classifier replaced by identity, so a forward pass
    yields the penultimate feature vector instead of class scores.

    We mutate a *copy*'s head attribute rather than registering a forward hook:
    the swap is visible, has no lifetime to manage, and makes it obvious that the
    "features" are simply the model's output once you remove the last layer.
    """
    import copy

    extractor = copy.deepcopy(model)
    attr = head_attr(arch)
    head = getattr(extractor, attr)
    if isinstance(head, nn.Linear):
        setattr(extractor, attr, nn.Identity())
    else:  # Sequential (MobileNet / EfficientNet) — drop only the final Linear
        last_idx = max(i for i, m in enumerate(head) if isinstance(m, nn.Linear))
        head[last_idx] = nn.Identity()
    return extractor


@torch.no_grad()
def extract_features(
    model: nn.Module,
    loader: DataLoader,
    arch: str = "resnet18",
    device: Optional[torch.device] = None,
    already_extractor: bool = False,
    warn_on_augmentation: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Run the frozen backbone over `loader` once. Returns (features [N, D], labels [N]).

    `model.eval()` is essential and not merely conventional: in train mode,
    BatchNorm would normalise each batch by *that batch's* statistics, so the
    feature vector for an image would depend on which other images happened to be
    batched with it. Cached features must be a function of the image alone.
    """
    device = device or config.get_device()
    extractor = model if already_extractor else as_feature_extractor(model, arch)
    extractor.to(device).eval()

    if warn_on_augmentation and _loader_is_augmented(loader):
        print(
            "  ⚠ This loader applies random augmentation. Cached features freeze ONE\n"
            "    random crop per image, so augmentation stops regularising anything.\n"
            "    Use augment=False when caching features for a linear probe."
        )

    feats = []
    labels = []
    for inputs, targets in loader:
        out = extractor(inputs.to(device))
        feats.append(out.flatten(1).cpu())
        labels.append(targets.cpu())
    return torch.cat(feats), torch.cat(labels)


def _loader_is_augmented(loader: DataLoader) -> bool:
    """Best-effort check for random transforms in the dataset pipeline."""
    ds = loader.dataset
    ds = getattr(ds, "dataset", ds)  # unwrap Subset
    tf = getattr(ds, "transform", None)
    if tf is None:
        return False
    return any("Random" in type(t).__name__ for t in getattr(tf, "transforms", []))


# ---------------------------------------------------------------------------
# Disk cache
# ---------------------------------------------------------------------------
@dataclass
class FeatureCache:
    """
    Persist extracted features so re-running a notebook cell is instant.

    The key includes architecture, dataset, split and image size, because every
    one of those changes the features. Getting the key wrong would serve stale
    vectors from a different backbone and produce a mystifying accuracy — so the
    key is a hash of all of them rather than a hand-written filename.
    """

    directory: str = DEFAULT_FEATURE_DIR

    def _path(self, **key: object) -> str:
        raw = "|".join(f"{k}={v}" for k, v in sorted(key.items()))
        digest = hashlib.sha1(raw.encode()).hexdigest()[:16]
        return os.path.join(self.directory, f"{digest}.pt")

    def get_or_extract(
        self,
        model: nn.Module,
        loader: DataLoader,
        *,
        dataset: str,
        arch: str,
        split: str,
        image_size: int,
        pretrained: bool = True,
        force: bool = False,
        verbose: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        os.makedirs(self.directory, exist_ok=True)
        path = self._path(
            dataset=dataset, arch=arch, split=split, image_size=image_size,
            pretrained=pretrained, n=len(loader.dataset),
        )
        if os.path.exists(path) and not force:
            blob = torch.load(path)
            if verbose:
                print(f"  ✓ features from cache ({blob['features'].shape[0]} × {blob['features'].shape[1]})")
            return blob["features"], blob["labels"]

        feats, labels = extract_features(model, loader, arch)
        torch.save({"features": feats, "labels": labels}, path)
        if verbose:
            print(f"  ✓ extracted and cached ({feats.shape[0]} × {feats.shape[1]}) → {path}")
        return feats, labels

    def clear(self) -> int:
        if not os.path.isdir(self.directory):
            return 0
        n = 0
        for f in os.listdir(self.directory):
            if f.endswith(".pt"):
                os.remove(os.path.join(self.directory, f))
                n += 1
        return n


# ---------------------------------------------------------------------------
# Does the frozen backbone already solve this? — measured, not assumed.
# ---------------------------------------------------------------------------
def feature_separability(features: torch.Tensor, labels: torch.Tensor) -> Dict[str, float]:
    """
    How well-organised are the frozen features, before you train anything?

    Returns:
      * `nearest_centroid_acc` — accuracy of simply assigning each point to the
        nearest class centroid. **No training at all.**
      * `chance` / `lift_over_chance` — the same number placed against the
        baseline of guessing. Raw accuracy is meaningless across datasets with
        different class counts: 83% on 10 classes is a far stronger result than
        83% on 2, where chance alone gets you 50%.
      * `between_within_ratio` — mean inter-centroid distance over mean
        within-class spread.

    A caution learned by running it: `between_within_ratio` is **not comparable
    across datasets with different numbers of classes**, because the mean
    inter-centroid distance is taken over a different number of pairs. Compare it
    between backbones on the *same* dataset, not between datasets. For the
    near/far domain question, the honest measurement is `lift_over_chance` — and,
    better still, the *headroom*: how much accuracy fine-tuning adds on top of the
    frozen probe. That is what `experiments.compare_strategies` measures.
    """
    x = features.float()
    y = labels
    classes = torch.unique(y)

    centroids = torch.stack([x[y == c].mean(0) for c in classes])
    within = torch.stack([torch.cdist(x[y == c], centroids[i : i + 1]).mean() for i, c in enumerate(classes)]).mean()
    pair = torch.cdist(centroids, centroids)
    n = len(classes)
    between = pair.sum() / max(1, (n * n - n))

    dists = torch.cdist(x, centroids)
    pred = classes[dists.argmin(1)]
    acc = float((pred == y).float().mean())

    chance = 1.0 / float(n)
    return {
        "nearest_centroid_acc": acc,
        "chance": chance,
        # How much of the gap between guessing and perfect the frozen features
        # already close, with zero training. Comparable across datasets.
        "lift_over_chance": (acc - chance) / (1.0 - chance),
        "between_within_ratio": float(between / (within + 1e-8)),
        "n_classes": int(n),
        "dim": int(x.shape[1]),
    }


def pca_2d(features: torch.Tensor, n_components: int = 2) -> np.ndarray:
    """
    Project features to 2D for plotting. Uses SVD directly — no sklearn needed,
    and it keeps visible that PCA is just a rotation onto the directions of
    greatest variance.
    """
    x = features.float()
    x = x - x.mean(0, keepdim=True)
    _, _, v = torch.pca_lowrank(x, q=min(n_components + 4, min(x.shape) - 1))
    return (x @ v[:, :n_components]).numpy()
