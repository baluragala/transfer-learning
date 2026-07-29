#!/usr/bin/env python
"""
prefetch_data.py — download everything BEFORE the session starts.
=================================================================

Run this the day before you teach, on the machine you will teach from, and again
in the room once you are on the venue's wifi. It fetches:

  * the hymenoptera dataset (~47 MB)
  * the EuroSAT dataset      (~94 MB)
  * pre-trained ImageNet weights for the architectures used (~45 MB for ResNet-18)
  * and optionally pre-computes the frozen-feature caches

Thirty learners simultaneously pulling 140 MB plus model weights over conference
wifi is a reliable way to lose the first fifteen minutes of a two-hour session.
This script is the insurance. If it fails, the `synthetic` dataset needs no
network at all and every notebook accepts `dataset="synthetic"`.

Usage
-----
    python scripts/prefetch_data.py                 # datasets + weights
    python scripts/prefetch_data.py --features      # also build feature caches
    python scripts/prefetch_data.py --arch resnet50 # extra architectures
"""
from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from transfer_learning import config, data, models  # noqa: E402


def fetch_datasets() -> None:
    print("\n[1/3] Datasets")
    t0 = time.time()

    print("  · hymenoptera (ants/bees) …")
    root = data.ensure_hymenoptera()
    print(f"    ✓ {root}")

    print("  · EuroSAT (satellite) …")
    bundle = data.load_dataset("eurosat", train_subset=5, val_subset=5)
    print(f"    ✓ {bundle.spec.name}: {bundle.num_classes} classes")

    print("  · synthetic (no network needed) …")
    syn = data.load_dataset("synthetic")
    print(f"    ✓ {syn.describe()}")

    print(f"  datasets ready in {time.time() - t0:.0f}s")


def fetch_weights(archs) -> None:
    print("\n[2/3] Pre-trained weights")
    for arch in archs:
        t0 = time.time()
        models.build_model(arch, num_classes=2, pretrained=True)
        print(f"  ✓ {arch} ({time.time() - t0:.0f}s)")


def build_feature_caches(archs) -> None:
    print("\n[3/3] Feature caches (optional, makes notebooks 02-04 instant)")
    from transfer_learning import pipeline

    for arch in archs:
        for ds in ("hymenoptera", "eurosat"):
            t0 = time.time()
            kwargs = {"train_subset": 200, "val_subset": 100} if ds == "eurosat" else {}
            pipeline.linear_probe(ds, arch=arch, epochs=1, verbose=False, **kwargs)
            print(f"  ✓ {arch} / {ds} ({time.time() - t0:.0f}s)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", action="append", default=None, help="extra architecture(s)")
    parser.add_argument("--features", action="store_true", help="also build feature caches")
    parser.add_argument("--skip-datasets", action="store_true")
    args = parser.parse_args()

    archs = args.arch or ["resnet18"]

    print(f"device: {config.device_name()}")
    print(f"cache : {data.DEFAULT_CACHE}")

    if not args.skip_datasets:
        fetch_datasets()
    fetch_weights(archs)
    if args.features:
        build_feature_caches(archs)
    else:
        print("\n[3/3] Feature caches skipped (pass --features to build them)")

    print("\n✅ Ready to teach. Nothing else needs the network.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
