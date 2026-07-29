"""
transfer_learning — a teaching package for the C7-W1-S2 live session.
=====================================================================

The one takeaway
----------------
    Pre-trained weights are a fragile asset you are borrowing.
    What you freeze, how fast you learn, and when you stop
    either preserve them or destroy them.

The cause→effect chain the session keeps returning to:

    unfrozen backbone + head-sized learning rate
        → catastrophic forgetting
            → worse than doing nothing

Module map
----------
    config       device, seeding, RunConfig
    data         hymenoptera (near domain) · eurosat (far domain) · synthetic
    models       pre-trained backbones, head surgery, trainable_summary
    freezing     ★ what trains and what doesn't — the core of the session
    safeguards   ★ warmup, discriminative LRs, gradual unfreezing, early stopping
    features     frozen backbone as a cached preprocessor (the fast path)
    train        instrumented training loop
    evaluate     metrics + weight/feature drift + diagnose()
    experiments  the strategy / LR / domain comparisons
    viz          plots that carry the arguments
    pipeline     TransferLearningRun + RunTrace (glass box)

Thirty-second demo
------------------
    from transfer_learning import RunConfig, TransferLearningRun

    trace = TransferLearningRun(RunConfig(
        name="frozen", dataset="hymenoptera", trainable="head", epochs=5
    )).execute()
    print(trace.show())
"""
# Submodules first. Order matters: a later `from .evaluate import evaluate` would
# otherwise rebind the package attribute `transfer_learning.evaluate` from the
# MODULE to the FUNCTION, and any internal `evaluate.evaluate(...)` call would then
# fail with "'function' object has no attribute 'evaluate'". The evaluation
# function is therefore exported as `evaluate_classifier`, leaving the module name
# unambiguous.
from . import (
    config,
    data,
    evaluate,
    experiments,
    features,
    freezing,
    models,
    pipeline,
    safeguards,
    train,
    viz,
)
from .config import DEFAULT_SEED, RunConfig, device_name, get_device, set_seed
from .data import DatasetBundle, get_dataloaders, load_dataset
from .evaluate import bn_stat_drift, diagnose, feature_drift, inference_latency, weight_drift
from .evaluate import evaluate as evaluate_classifier
from .features import FeatureCache, extract_features, feature_separability
from .freezing import (
    GradualUnfreezer,
    describe_groups,
    freeze_batchnorm,
    layer_groups,
    param_groups,
    set_trainable,
)
from .models import build_model, print_trainable_summary, snapshot_backbone, trainable_summary
from .pipeline import RunTrace, TransferLearningRun, linear_probe
from .safeguards import EarlyStopping, WarmupScheduler, print_checklist
from .train import History, evaluate_model, train_linear_probe, train_model

__version__ = "1.0.0"

__all__ = [
    "RunConfig",
    "DEFAULT_SEED",
    "get_device",
    "device_name",
    "set_seed",
    "load_dataset",
    "get_dataloaders",
    "DatasetBundle",
    "build_model",
    "trainable_summary",
    "print_trainable_summary",
    "snapshot_backbone",
    "set_trainable",
    "layer_groups",
    "describe_groups",
    "param_groups",
    "freeze_batchnorm",
    "GradualUnfreezer",
    "WarmupScheduler",
    "EarlyStopping",
    "print_checklist",
    "extract_features",
    "feature_separability",
    "FeatureCache",
    "train_model",
    "train_linear_probe",
    "evaluate_model",
    "History",
    "evaluate_classifier",
    "weight_drift",
    "bn_stat_drift",
    "feature_drift",
    "inference_latency",
    "diagnose",
    "TransferLearningRun",
    "RunTrace",
    "linear_probe",
]


def hello() -> str:
    """Smoke test — prints the environment. Run this first in any notebook."""
    from . import config

    env = config.describe_environment()
    msg = (
        f"transfer_learning v{__version__}  |  torch {env['torch']}  |  device: {env['device']}"
    )
    print(msg)
    return msg
