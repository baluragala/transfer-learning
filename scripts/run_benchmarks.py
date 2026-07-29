#!/usr/bin/env python
"""
run_benchmarks.py — regenerate every number quoted in the teaching materials.
=============================================================================

Every accuracy, drift value and timing in the notebooks, slides and teaching docs
comes from `data/results/*.json`, and this script is what produces them. Nothing
in this package quotes a number that was not measured by a run recorded here.

Usage
-----
    python scripts/run_benchmarks.py                # all benchmarks
    python scripts/run_benchmarks.py strategies     # just one
    python scripts/run_benchmarks.py --list

On an Apple M-series GPU the full suite takes roughly 6-8 minutes. On a plain
CPU expect 25-40 minutes — which is exactly why the results are committed to the
repo, so neither instructors nor learners need to re-run them to teach or study
from them.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from transfer_learning import config, experiments, pipeline  # noqa: E402
from transfer_learning.config import RunConfig  # noqa: E402

RESULTS = os.environ.get("TL_RESULTS_DIR", "data/results")


# ---------------------------------------------------------------------------
def bench_strategies_near():
    """The four-way strategy comparison on the NEAR-domain dataset."""
    base = RunConfig(dataset="hymenoptera", epochs=6, batch_size=32, patience=None, image_size=160)
    traces = experiments.compare_strategies("hymenoptera", base=base, verbose=True)
    experiments.save_traces(traces, "strategies_hymenoptera", RESULTS)
    return traces


def bench_strategies_far():
    """The same comparison on the FAR-domain dataset — where the verdict flips."""
    base = RunConfig(
        dataset="eurosat", epochs=6, batch_size=64, patience=None,
        image_size=112, train_subset=200, val_subset=100,
    )
    traces = experiments.compare_strategies("eurosat", base=base, verbose=True)
    experiments.save_traces(traces, "strategies_eurosat", RESULTS)
    return traces


def bench_lr_sweep_near():
    """
    Backbone LR sweep with everything unfrozen, on the near domain.

    This is where the learning rate is decisive: with 244 images and features that
    already fit the task, a large backbone LR has nothing to gain and everything
    to destroy.
    """
    base = RunConfig(
        dataset="hymenoptera", epochs=6, batch_size=32, trainable="all",
        head_lr=1e-3, patience=None, image_size=160,
    )
    traces = experiments.compare_learning_rates(
        "hymenoptera", backbone_lrs=(1e-2, 1e-3, 1e-4, 1e-5, 1e-6), base=base, verbose=True
    )
    experiments.save_traces(traces, "lr_sweep_hymenoptera", RESULTS)
    return traces


def bench_lr_sweep_far():
    """The same sweep on the far domain, where the optimum sits much higher."""
    base = RunConfig(
        dataset="eurosat", epochs=6, batch_size=64, trainable="all",
        head_lr=1e-3, patience=None, image_size=112, train_subset=200, val_subset=100,
    )
    traces = experiments.compare_learning_rates(
        "eurosat", backbone_lrs=(1e-2, 1e-3, 1e-4, 1e-5, 1e-6), base=base, verbose=True
    )
    experiments.save_traces(traces, "lr_sweep_eurosat", RESULTS)
    return traces


def bench_domains():
    """How ready are the frozen features for each domain, before any training?"""
    out = experiments.compare_domains(("hymenoptera", "eurosat"), train_subset=200, verbose=True)
    _write_json("domain_readiness", out)
    return out


def bench_data_sizes():
    """Frozen-backbone accuracy vs. images per class — the 'how much data' axis."""
    out = {}
    for ds in ("hymenoptera", "eurosat"):
        print(f"\n▶ data-size sweep: {ds}")
        sizes = (5, 10, 25, 50, 100) if ds == "hymenoptera" else (5, 10, 25, 50, 100, 200)
        out[ds] = experiments.compare_data_sizes(ds, sizes=sizes, verbose=True)
    _write_json("data_size_sweep", out)
    return out


def bench_gradual_unfreezing():
    """
    Gradual unfreezing vs. all-at-once, and the interaction with learning rate.

    Three arms, 10 epochs each so every schedule has room to settle after its
    final unfreeze:

      1. all-at-once at the naive LR      — the baseline failure
      2. gradual at the naive LR          — does ORDER alone fix a bad LR?
      3. gradual + discriminative LR      — the combination as intended

    Arm 2 is the interesting one, and the reason this benchmark reports **best**
    epoch alongside final: at a naive LR every unfreeze event re-injects the
    damage, so the curve saws. Reporting only the final epoch would credit or
    blame the schedule for wherever the saw happened to land.
    """
    from transfer_learning.pipeline import TransferLearningRun

    schedule = {0: "head", 3: "layer4+", 6: "layer3+"}
    arms = [
        ("all-at-once (naive LR)", None, "all", 1e-3),
        ("gradual (naive LR)", schedule, "layer3+", 1e-3),
        ("gradual + discriminative LR", schedule, "layer3+", 1e-5),
    ]
    traces = []
    for name, sched, trainable, blr in arms:
        cfg = RunConfig(
            name=name, dataset="hymenoptera", epochs=10, batch_size=32,
            trainable=trainable, head_lr=1e-3, backbone_lr=blr,
            patience=None, image_size=160,
        )
        print(f"\n{'─' * 72}\n▶ {cfg.summary()}\n{'─' * 72}")
        traces.append(TransferLearningRun(cfg, unfreeze_schedule=sched, verbose=True).execute())

    print("\n" + experiments.comparison_table(traces))
    print(f"\n{'run':<32}{'final':>9}{'best':>9}{'best ep':>9}")
    print("-" * 59)
    for t in traces:
        print(f"{t.config['name']:<32}{t.val_acc:>9.4f}"
              f"{t.history['best_val_acc']:>9.4f}{t.history['best_epoch'] + 1:>9}")
    experiments.save_traces(traces, "gradual_unfreezing", RESULTS)
    return traces


def bench_bn_trap():
    """
    The BatchNorm question, on BOTH domains: identical frozen-backbone runs
    differing only in whether BN running statistics were also frozen.

    Both report the same trainable parameter count, so the parameter summary
    cannot distinguish them — which is what makes this worth a dedicated
    benchmark. Run on both datasets because the answer is not the same on each,
    and a one-dataset result here would teach a rule that does not hold.
    """
    from transfer_learning.pipeline import TransferLearningRun

    settings = {
        "hymenoptera": dict(image_size=160, batch_size=16, train_subset=None, val_subset=None),
        "eurosat": dict(image_size=112, batch_size=16, train_subset=100, val_subset=100),
    }
    traces = []
    for ds, kw in settings.items():
        for label, freeze_bn in [("BN frozen", True), ("BN adapting", False)]:
            cfg = RunConfig(
                name=f"{ds}: {label}", dataset=ds, epochs=6,
                trainable="head", head_lr=1e-3, freeze_bn_stats=freeze_bn,
                patience=None, **kw,
            )
            print(f"\n{'─' * 72}\n▶ {cfg.summary()}  freeze_bn_stats={freeze_bn}\n{'─' * 72}")
            traces.append(TransferLearningRun(cfg, verbose=True).execute())
    print("\n" + experiments.comparison_table(traces))
    experiments.save_traces(traces, "batchnorm_trap", RESULTS)
    return traces


# ---------------------------------------------------------------------------
def _write_json(name: str, payload) -> str:
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, f"{name}.json")
    with open(path, "w") as fh:
        json.dump({"name": name, "environment": config.describe_environment(), "data": payload}, fh, indent=2)
    print(f"  → {path}")
    return path


BENCHMARKS = {
    "strategies-near": bench_strategies_near,
    "strategies-far": bench_strategies_far,
    "lr-sweep-near": bench_lr_sweep_near,
    "lr-sweep-far": bench_lr_sweep_far,
    "domains": bench_domains,
    "data-sizes": bench_data_sizes,
    "gradual": bench_gradual_unfreezing,
    "batchnorm": bench_bn_trap,
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*", help="benchmarks to run (default: all)")
    parser.add_argument("--list", action="store_true", help="list available benchmarks")
    args = parser.parse_args()

    if args.list:
        for key, fn in BENCHMARKS.items():
            first_line = (fn.__doc__ or "").strip().split("\n")[0]
            print(f"  {key:<18}{first_line}")
        return 0

    names = args.names or list(BENCHMARKS)
    unknown = [n for n in names if n not in BENCHMARKS]
    if unknown:
        print(f"Unknown benchmark(s): {unknown}\nAvailable: {list(BENCHMARKS)}")
        return 1

    print(f"device: {config.device_name()}   results → {RESULTS}/\n")
    t0 = time.time()
    for name in names:
        print(f"\n{'=' * 78}\n== {name}\n{'=' * 78}")
        BENCHMARKS[name]()
    print(f"\nAll done in {time.time() - t0:.0f}s. Results in {RESULTS}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
