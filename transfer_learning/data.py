"""
data.py — the two datasets that make the session's argument, plus a fallback.
============================================================================

WHY
---
Transfer learning has no single right answer. "Should I freeze the backbone or
fine-tune it?" is answered by *your data*, and the two variables that decide it
are *how much* you have and *how far it sits from what the model was pre-trained
on*. A session with one dataset can only assert that. A session with two — one
near ImageNet, one far from it — can **demonstrate** it: run the identical recipe
on both and watch the verdict flip.

"What happens if you get this wrong?" Judging a strategy on a single dataset is
how people end up with a rule of thumb ("always freeze the backbone") that fails
silently the first time their domain shifts. The rule is not about the strategy;
it is about the fit between the strategy and the data.

WHAT
----
| key           | what it is                          | domain vs ImageNet | why it's here |
|---------------|-------------------------------------|--------------------|---------------|
| `hymenoptera` | 244 photos of ants and bees         | **near** — ants and bees are literally ImageNet classes | frozen backbone should win outright |
| `eurosat`     | Sentinel-2 satellite tiles, 10 classes, 64x64 | **far** — overhead multispectral land cover, and a resolution shift too | frozen backbone should hit a ceiling |
| `synthetic`   | procedurally drawn shapes           | far, and fake      | zero-network fallback so class never stalls on wifi |

EuroSAT carries a second, subtler shift worth naming out loud: its images are
64x64, while the backbone was pre-trained at 224x224. Domain shift is not only
about *content* — resolution, sensor, and framing all count.

HOW
---
Everything returns a `DatasetBundle` (train set, val set, class names, spec) so
downstream code never cares which dataset it got. Subsetting is **class-balanced
and seeded** — capping images per class rather than taking the first N — because
an accidentally imbalanced subset would quietly explain away a result we intend
to attribute to freezing strategy.
"""
from __future__ import annotations

import os
import random
import urllib.request
import zipfile
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Dataset, Subset

from . import config

# ImageNet statistics. Non-negotiable when using pre-trained weights: the network
# learned its features on inputs normalised this way, so feeding it differently
# normalised pixels is itself a small domain shift you have introduced by accident.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

DEFAULT_CACHE = os.environ.get("TL_DATA_DIR", "data/cache")

HYMENOPTERA_URL = "https://download.pytorch.org/tutorial/hymenoptera_data.zip"


# ---------------------------------------------------------------------------
# Dataset registry
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DatasetSpec:
    key: str
    name: str
    domain: str  # "near" | "far"
    description: str
    native_size: int
    default_image_size: int
    teaching_note: str


REGISTRY: Dict[str, DatasetSpec] = {
    "hymenoptera": DatasetSpec(
        key="hymenoptera",
        name="Hymenoptera (ants vs bees)",
        domain="near",
        description="244 training photos, 2 classes. Everyday close-up photography.",
        native_size=500,
        default_image_size=160,
        teaching_note=(
            "ImageNet contains both 'ant' and several bee classes, so the frozen "
            "backbone already computes almost exactly the features this task needs. "
            "Small data + near domain is the textbook case for freezing everything "
            "and training only the head."
        ),
    ),
    "eurosat": DatasetSpec(
        key="eurosat",
        name="EuroSAT (Sentinel-2 land cover)",
        domain="far",
        description="27,000 satellite tiles, 10 land-cover classes, 64x64 px.",
        native_size=64,
        default_image_size=112,
        teaching_note=(
            "Overhead satellite imagery shares almost no object-level structure with "
            "ImageNet's ground-level photos, and at 64x64 it is far below the 224x224 "
            "the backbone was trained at. Two shifts at once — content and resolution. "
            "Expect the frozen backbone to hit a ceiling that only unfreezing can raise."
        ),
    ),
    "synthetic": DatasetSpec(
        key="synthetic",
        name="Synthetic shapes",
        domain="far",
        description="Procedurally drawn shapes on textured backgrounds, 4 classes.",
        native_size=128,
        default_image_size=112,
        teaching_note=(
            "Generated on the fly, so it needs no network at all. Use it when the "
            "venue wifi dies, or to sanity-check that the training loop works before "
            "spending time on a real download."
        ),
    ),
}


@dataclass
class DatasetBundle:
    """What every downstream module actually consumes."""

    train: Dataset
    val: Dataset
    classes: List[str]
    spec: DatasetSpec
    image_size: int

    @property
    def num_classes(self) -> int:
        return len(self.classes)

    def describe(self) -> str:
        return (
            f"{self.spec.name} [{self.spec.domain} domain]  "
            f"train={len(self.train)}  val={len(self.val)}  "
            f"classes={self.num_classes}  input={self.image_size}px"
        )


# ---------------------------------------------------------------------------
# Transforms — augmentation is a safeguard, not decoration.
# ---------------------------------------------------------------------------
def build_transforms(image_size: int, train: bool, augment: bool = True):
    """
    Train-time augmentation matters most exactly when you unfreeze: more trainable
    parameters on the same small dataset means more capacity to memorise it.
    Augmentation is one of the cheapest guards against that (see `safeguards.py`).

    Note the asymmetry — we augment training data and never augment validation
    data. Augmenting validation would make the score noisy and optimistic, and
    every comparison in this session depends on the val number being honest.
    """
    from torchvision import transforms

    normalize = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    if train and augment:
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(image_size, scale=(0.7, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                normalize,
            ]
        )
    # Deterministic path: resize the short side, then centre-crop.
    return transforms.Compose(
        [
            transforms.Resize(int(image_size * 1.14)),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            normalize,
        ]
    )


# ---------------------------------------------------------------------------
# Class-balanced, seeded subsetting.
# ---------------------------------------------------------------------------
def _targets_of(dataset) -> List[int]:
    """Class label per index, without paying to decode any images."""
    if hasattr(dataset, "targets"):
        return [int(t) for t in dataset.targets]
    if hasattr(dataset, "samples"):
        return [int(s[1]) for s in dataset.samples]
    if hasattr(dataset, "labels"):
        return [int(t) for t in dataset.labels]
    return [int(dataset[i][1]) for i in range(len(dataset))]


def balanced_subset(dataset, per_class: int, seed: int = config.DEFAULT_SEED) -> Subset:
    """
    Keep at most `per_class` examples of each class, sampled with a fixed seed.

    Deliberately *not* `dataset[:N]`: ImageFolder orders images by class, so a
    naive head-slice can hand you a single-class training set. Balanced sampling
    keeps the comparisons in this session about the thing we are varying.
    """
    targets = _targets_of(dataset)
    by_class: Dict[int, List[int]] = {}
    for idx, label in enumerate(targets):
        by_class.setdefault(label, []).append(idx)
    rng = random.Random(seed)
    keep: List[int] = []
    for label in sorted(by_class):
        idxs = by_class[label][:]
        rng.shuffle(idxs)
        keep.extend(idxs[:per_class])
    keep.sort()
    return Subset(dataset, keep)


# ---------------------------------------------------------------------------
# Loaders per dataset
# ---------------------------------------------------------------------------
def ensure_hymenoptera(cache_dir: str = DEFAULT_CACHE) -> str:
    """Download + unzip the ants/bees set on first use; a no-op afterwards."""
    root = os.path.join(cache_dir, "hymenoptera_data")
    if os.path.isdir(os.path.join(root, "train")):
        return root
    os.makedirs(cache_dir, exist_ok=True)
    zip_path = os.path.join(cache_dir, "hymenoptera_data.zip")
    if not os.path.exists(zip_path):
        print(f"Downloading hymenoptera (~47 MB) → {zip_path}")
        urllib.request.urlretrieve(HYMENOPTERA_URL, zip_path)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(cache_dir)
    return root


def _load_hymenoptera(image_size: int, augment: bool, cache_dir: str) -> Tuple:
    from torchvision.datasets import ImageFolder

    root = ensure_hymenoptera(cache_dir)
    train = ImageFolder(os.path.join(root, "train"), build_transforms(image_size, True, augment))
    val = ImageFolder(os.path.join(root, "val"), build_transforms(image_size, False))
    return train, val, train.classes


def _load_eurosat(
    image_size: int, augment: bool, cache_dir: str, seed: int, val_fraction: float = 0.25
) -> Tuple:
    """
    EuroSAT ships as one flat set, so we make our own split.

    The split is **seeded and disjoint by index**, computed once and applied to two
    dataset objects that differ only in their transform. Doing it this way means the
    training set gets augmentation and the validation set does not, while neither
    can ever see the other's images.
    """
    from torchvision.datasets import EuroSAT

    os.makedirs(cache_dir, exist_ok=True)
    base_train = EuroSAT(root=cache_dir, download=True, transform=build_transforms(image_size, True, augment))
    base_val = EuroSAT(root=cache_dir, download=True, transform=build_transforms(image_size, False))

    targets = _targets_of(base_train)
    by_class: Dict[int, List[int]] = {}
    for idx, label in enumerate(targets):
        by_class.setdefault(label, []).append(idx)

    rng = random.Random(seed)
    train_idx: List[int] = []
    val_idx: List[int] = []
    for label in sorted(by_class):
        idxs = by_class[label][:]
        rng.shuffle(idxs)
        cut = int(len(idxs) * val_fraction)
        val_idx.extend(idxs[:cut])
        train_idx.extend(idxs[cut:])

    train = Subset(base_train, sorted(train_idx))
    val = Subset(base_val, sorted(val_idx))
    return train, val, list(base_train.classes)


class SyntheticShapes(Dataset):
    """
    Four shape classes drawn on noisy backgrounds, generated deterministically
    from `seed`. No files, no network — the equivalent of an offline mock.

    Shape is the only reliable signal — colour and background are randomised so
    they cannot be memorised. In practice a frozen backbone plus a linear probe
    solves it **perfectly (100%)**, so treat it as a *smoke test*, not a
    challenge: it confirms the pipeline works end to end and lets a keyless,
    networkless room follow every mechanism. It will not reproduce the
    near/far-domain contrast, because there is no headroom left for unfreezing to
    demonstrate.
    """

    CLASSES = ["circle", "square", "triangle", "cross"]

    def __init__(self, n_per_class: int = 120, image_size: int = 112, seed: int = 0, transform=None):
        self.transform = transform
        self.image_size = image_size
        self.labels: List[int] = []
        self._params: List[Tuple[int, int]] = []
        for label in range(len(self.CLASSES)):
            for i in range(n_per_class):
                self.labels.append(label)
                self._params.append((label, seed * 100_003 + label * 1_009 + i))

    def __len__(self) -> int:
        return len(self.labels)

    def _draw(self, label: int, seed: int) -> Image.Image:
        rng = random.Random(seed)
        s = 128
        bg = tuple(rng.randint(40, 210) for _ in range(3))
        img = Image.new("RGB", (s, s), bg)
        # Background speckle, so the classifier cannot win on flat colour alone.
        px = img.load()
        for _ in range(600):
            x, y = rng.randrange(s), rng.randrange(s)
            px[x, y] = tuple(min(255, max(0, c + rng.randint(-60, 60))) for c in bg)
        draw = ImageDraw.Draw(img)
        fg = tuple(rng.randint(0, 255) for _ in range(3))
        m = rng.randint(20, 34)
        box = [m, m, s - m, s - m]
        if label == 0:
            draw.ellipse(box, fill=fg)
        elif label == 1:
            draw.rectangle(box, fill=fg)
        elif label == 2:
            draw.polygon([(s // 2, m), (m, s - m), (s - m, s - m)], fill=fg)
        else:
            w = (s - 2 * m) // 3
            draw.rectangle([s // 2 - w // 2, m, s // 2 + w // 2, s - m], fill=fg)
            draw.rectangle([m, s // 2 - w // 2, s - m, s // 2 + w // 2], fill=fg)
        return img

    def __getitem__(self, idx: int):
        label, seed = self._params[idx]
        img = self._draw(label, seed)
        if self.transform is not None:
            img = self.transform(img)
        return img, label


def _load_synthetic(image_size: int, augment: bool, seed: int) -> Tuple:
    train = SyntheticShapes(120, image_size, seed=seed, transform=build_transforms(image_size, True, augment))
    val = SyntheticShapes(40, image_size, seed=seed + 777, transform=build_transforms(image_size, False))
    return train, val, SyntheticShapes.CLASSES


# ---------------------------------------------------------------------------
# The one entry point notebooks call.
# ---------------------------------------------------------------------------
def load_dataset(
    key: str = "hymenoptera",
    image_size: Optional[int] = None,
    augment: bool = True,
    train_subset: Optional[int] = None,
    val_subset: Optional[int] = None,
    seed: int = config.DEFAULT_SEED,
    cache_dir: str = DEFAULT_CACHE,
) -> DatasetBundle:
    """
    Load a registered dataset by key.

    `train_subset` / `val_subset` cap images **per class**, which is how the
    notebooks run inside a 60-minute block on a CPU — and also how we stage the
    "how much data do you have?" axis of the decision framework on demand, by
    shrinking a dataset deliberately.
    """
    if key not in REGISTRY:
        raise KeyError(f"Unknown dataset {key!r}. Available: {sorted(REGISTRY)}")
    spec = REGISTRY[key]
    size = image_size or spec.default_image_size

    if key == "hymenoptera":
        train, val, classes = _load_hymenoptera(size, augment, cache_dir)
    elif key == "eurosat":
        train, val, classes = _load_eurosat(size, augment, cache_dir, seed)
    else:
        train, val, classes = _load_synthetic(size, augment, seed)

    if train_subset:
        train = balanced_subset(train, train_subset, seed)
    if val_subset:
        val = balanced_subset(val, val_subset, seed)

    return DatasetBundle(train=train, val=val, classes=classes, spec=spec, image_size=size)


def get_dataloaders(
    bundle: DatasetBundle,
    batch_size: int = 32,
    num_workers: int = 0,
    seed: int = config.DEFAULT_SEED,
    shuffle_train: bool = True,
) -> Tuple[DataLoader, DataLoader]:
    """Standard loaders with seeded shuffling so epoch order is reproducible."""
    generator = torch.Generator()
    generator.manual_seed(seed)
    train_loader = DataLoader(
        bundle.train,
        batch_size=batch_size,
        shuffle=shuffle_train,
        num_workers=num_workers,
        generator=generator,
        worker_init_fn=config.seed_worker if num_workers else None,
        drop_last=False,
    )
    val_loader = DataLoader(
        bundle.val,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    return train_loader, val_loader


# ---------------------------------------------------------------------------
# Display helpers — used by viz.py and the notebooks.
# ---------------------------------------------------------------------------
def denormalize(tensor: torch.Tensor) -> np.ndarray:
    """Undo ImageNet normalisation so a tensor can actually be looked at."""
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    img = tensor.detach().cpu() * std + mean
    return img.clamp(0, 1).permute(1, 2, 0).numpy()


def class_counts(dataset) -> Dict[int, int]:
    counts: Dict[int, int] = {}
    for label in _targets_of(dataset):
        counts[label] = counts.get(label, 0) + 1
    return dict(sorted(counts.items()))


def describe_registry() -> str:
    """Printable table of what's available — used in notebook 01."""
    lines = [f"{'key':<14}{'domain':<8}{'native':<9}description"]
    lines.append("-" * 78)
    for spec in REGISTRY.values():
        lines.append(f"{spec.key:<14}{spec.domain:<8}{str(spec.native_size)+'px':<9}{spec.description}")
    return "\n".join(lines)
