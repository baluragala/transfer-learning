# Transfer Learning — Teaching Package Design

**Date:** 2026-07-29
**Source agenda:** `Agenda_C7_GenAI_W1S2_TransferLearning_Learner.pdf` (120-min live session, C7-W1-S2)
**Reference style:** `../gen-ai/building-rag-pipelines`

## Goal

A complete, extensive hands-on teaching package for a 120-minute live session that teaches
**transfer learning as a sequence of engineering decisions** — what to freeze, how fast to
learn, when to stop — following a **WHY → WHAT → HOW** pedagogy. Learners perform partial
retraining with a frozen backbone, then learn when and how to safely extend to full
fine-tuning, and leave able to justify the choice from dataset size, domain similarity, and
performance needs.

## The one takeaway (say it three times)

> *Pre-trained weights are a fragile asset you are borrowing. What you freeze, how fast you
> learn, and when you stop either preserve them or destroy them — downloading the model is
> the easy part.*

**Central cause→effect chain** (the analogue of the RAG package's *bad chunking → poor
retrieval → bad answer*):

```
unfrozen backbone + head-sized learning rate → catastrophic forgetting → worse than doing nothing
```

**Recurring question** at every decision point: **"What happens if you get this decision wrong?"**
Each decision has a named, demonstrable failure mode:

| Decision | Get it wrong → | Failure mode |
|---|---|---|
| What to freeze | freeze everything on a far domain | accuracy ceiling / underfitting |
| What to freeze | freeze nothing, small dataset | overfit + forgetting |
| Learning rate | one LR for random head + trained backbone | head's first gradients wreck the backbone |
| BatchNorm | `requires_grad=False` but module left in train mode | running stats keep drifting — silent degradation |
| Head init | reuse/retain old classifier | garbage gradients flow into the backbone |
| Stopping | no val split, no early stop | overfits 244 images in 3 epochs |

## Non-negotiable constraints (from agenda + user decisions)

- **Framework:** PyTorch + torchvision. Freeze/unfreeze must be *visible* (`requires_grad`,
  param groups, BN eval mode), not hidden behind a one-line flag.
- **Compute:** CPU-first. Every cell completes in ~2 min on a plain laptop CPU via
  pre-extracted frozen features, capped subsets, and small input sizes. Auto-detects and
  transparently accelerates on MPS (Apple Silicon) or CUDA (Colab).
- **Datasets:** two, chosen to give *opposite verdicts* — near-domain (hymenoptera
  ants/bees) and far-domain (EuroSAT satellite tiles) — plus a synthetic zero-network
  fallback so the session always runs.
- **Notebooks must be Google Colab compatible** (self-bootstrapping first cell: pip install,
  clone package, cache datasets).
- **Pedagogy:** every block = WHY (motivation + "what if you get this wrong?") → WHAT
  (concept, trade-offs, do's/don'ts, failure modes) → HOW (explicit PyTorch first).
  Predict-before-run cells; compare outputs across freezing strategies / learning rates;
  a frozen-vs-trainable stack diagram revisited at every notebook.
- **No invented numbers.** Every metric quoted in notebooks, slides, or teaching docs is
  produced by an actual recorded run and stored in `data/results/`.

## The decision framework learners leave with

```
                        SMALL dataset                 LARGE dataset
                 ┌────────────────────────────┬────────────────────────────┐
 NEAR domain     │  Freeze backbone.          │  Fine-tune last block(s).  │
 (ImageNet-like) │  Train head only.          │  Discriminative LRs.       │
                 │  Linear probe is enough.   │                            │
                 ├────────────────────────────┼────────────────────────────┤
 FAR domain      │  Freeze early blocks,      │  Full fine-tune.           │
 (satellite,     │  train later blocks+head.  │  Low LR + warmup +         │
  medical, …)    │  Augment hard.             │  layer-wise LR decay.      │
                 └────────────────────────────┴────────────────────────────┘
```

## Components

1. **`transfer_learning/`** — reusable package, single source of truth imported by every notebook:

   | Module | Responsibility |
   |---|---|
   | `config.py` | device auto-detect (cuda/mps/cpu), seeding, determinism, `RunConfig` |
   | `data.py` | dataset registry (`hymenoptera`, `eurosat`, `synthetic`), download+cache, class-balanced subsets, train/eval transforms, dataloaders |
   | `models.py` | `build_model()` from torchvision weights, head surgery, `trainable_summary()` (frozen vs trainable param counts — the glass box) |
   | `freezing.py` | **core module**: named layer groups per architecture, `set_trainable(spec)`, BatchNorm stat freezing, discriminative-LR param groups, gradual-unfreeze schedule |
   | `features.py` | frozen-backbone feature extraction + on-disk cache → linear probe in seconds (what makes CPU-first viable) |
   | `train.py` | train/eval loops, `History`, early stopping, grad-norm tracking, per-epoch timing, best-checkpoint capture |
   | `evaluate.py` | accuracy, per-class accuracy, confusion matrix, inference latency, and **feature-drift** (cosine distance of backbone features from the pre-trained model — forgetting, quantified) |
   | `safeguards.py` | the agenda's "practical safeguards", named so learners can point at them: LR warmup, layer-wise LR decay, gradual unfreezing, early stopping, best-checkpoint restore, grad clipping |
   | `experiments.py` | `compare_strategies()` → `scratch / frozen / partial / full` on one dataset, returns a comparison table |
   | `viz.py` | training curves, strategy comparison bars, confusion matrix, PCA feature-space before/after, prediction grids |
   | `pipeline.py` | `TransferLearningRun` end-to-end + `RunTrace` (what was frozen, which LRs, how long, what happened) |

   `freezing.py` and `safeguards.py` are deliberately separate modules: they are the two
   learning objectives that have no home in an ordinary training script.

2. **`notebooks/`** — 6 Colab-compatible notebooks, mapped to the agenda's 30/60/30 split.
3. **`data/`** — `cache/` (downloads, gitignored), `samples/` (a few bundled images for docs),
   `results/*.json` (recorded benchmark runs).
4. **`slides/transfer_learning.html`** — self-contained reveal.js deck, SVG diagrams
   (frozen/trainable stack, decision matrix, LR schedules, forgetting chart), speaker notes.
5. **`teaching/`** — `instructor_guide.md` (minute-by-minute over 120 min), `learner_handout.md`,
   `exercises.md` (graded ⭐/⭐⭐/⭐⭐⭐ + capstone), `solutions/solutions.md`.
6. **`scripts/`** — `setup.sh`, `setup.ps1` (venv + "Python (Transfer Learning)" kernel),
   `prefetch_data.py` (pre-download datasets before class — venue wifi insurance),
   `run_benchmarks.py` (regenerate `data/results/`).

## Notebook ↔ agenda ↔ timing

| # | Notebook | Agenda block | Min | Mode |
|---|---|---|---|---|
| 01 | `01_why_transfer_learning.ipynb` | Transfer learning fundamentals | 15 | Conceptual |
| 02 | `02_what_pretrained_models_know.ipynb` | Transfer learning fundamentals | 15 | Concept + demo |
| 03 | `03_partial_retraining.ipynb` | Partial retraining | 30 | Guided practice |
| 04 | `04_choosing_what_to_freeze.ipynb` | Partial retraining | 30 | Guided practice |
| 05 | `05_full_fine_tuning.ipynb` | Full fine-tuning | 20 | Demonstration |
| 06 | `06_decision_framework.ipynb` | Conclusion + debug-a-bad-run | 10 | Demonstration |

Totals match the agenda exactly: 30 conceptual · 60 guided practice · 30 demonstration.

## Results to reproduce (measured, then locked into the docs)

1. **Near domain, small data (hymenoptera).** Frozen backbone + linear head vs. the same
   ResNet-18 trained from scratch on the same 244 images. Expected shape: transfer wins
   decisively, in under a minute of CPU. This is the motivation, quantified.
2. **Far domain (EuroSAT).** Frozen backbone plateaus; naive full fine-tuning at the head's
   learning rate **collapses below the frozen baseline** (catastrophic forgetting, visible in
   one chart); discriminative LRs + warmup then recover and beat the frozen baseline. This
   single comparison is the entire "when and how to fine-tune safely" argument.

Actual numbers are recorded by `scripts/run_benchmarks.py` into `data/results/` and quoted
from there. If a measured result contradicts the expected shape above, the *measurement*
wins and the teaching narrative is rewritten around it.

### What the measurements actually showed (and what got rewritten)

Three predictions above were wrong, and the narrative was rebuilt around the data. Recording
them here because the corrections turned out to be better teaching than the plan was.

1. **The naive-LR collapse is domain-dependent, not universal.** Predicted: naive full
   fine-tuning collapses on EuroSAT. Measured: it collapses on **hymenoptera** (0.8366 vs a
   0.9150 frozen baseline) and does **not** collapse on EuroSAT (0.8830 vs 0.6940) — where
   rewriting features is the correct thing to do. This is a stronger lesson: *the same naive
   setting is catastrophic in one regime and nearly optimal in the other*, which is exactly
   why the session teaches a decision procedure rather than a rule.

2. **The frozen backbone loses to from-scratch on the far domain.** Not anticipated. On
   EuroSAT, frozen (0.6940) is beaten by training from scratch (0.7190). "Transfer learning
   always helps" is now an explicit misconception in the instructor guide, with a measurement
   behind it.

3. **Freezing BatchNorm statistics is not a safeguard.** Predicted: freezing them is the
   correct fix. Measured: letting them adapt **helped on both datasets** — +2.0 points on
   hymenoptera, +17.3 on EuroSAT. It is free domain adaptation at zero trainable parameters.
   The teaching point moved from "always freeze BN" to *"this is a decision you are making
   whether you know it or not; it makes your frozen baseline not actually frozen and your
   results batch-size-dependent."* `safeguards.py` now explicitly excludes it from the
   safeguard list.

Two correctness bugs were found by checking measurements against expectations, both fixed
and both now documented in the code as the reason the API is shaped the way it is:

- **`weight_drift` over-matched parameter names.** Relative names (`0.conv1.weight`) are
  suffixes of other groups' qualified names (`layer2.0.conv1.weight`), so every group matched
  every other group's parameters and all groups reported near-identical drift. Fixed to match
  on fully-qualified module prefixes; a frozen group now reads exactly `0.0`, which is what
  makes it usable as a freeze verification.
- **`weight_drift` mixed parameters with BatchNorm buffers**, so a gradient-free BN drift
  looked like a weight update. Split into `weight_drift` (parameters) and `bn_stat_drift`
  (buffers) — two mechanisms, two measurements, which is what lets a learner attribute a
  change to the right cause.

Also corrected: `feature_separability`'s `between_within_ratio` is not comparable across
datasets with different class counts (the inter-centroid mean is over a different number of
pairs). Added `chance` and `lift_over_chance`, and the docs now compare lift.

## Success criteria

- Every notebook runs top-to-bottom on CPU with no GPU and no API keys; total guided-practice
  runtime fits the 60-minute block with room for discussion.
- Package installs and imports cleanly in a fresh venv on Python 3.13 (verify torch
  compatibility first; fall back to a pinned older Python and document it if needed).
- Each notebook has explicit WHY/WHAT/HOW sections, a predict-before-run cell, and at least
  one output comparison.
- Notebooks import the package rather than duplicating it.
- `freezing.py` supports at minimum ResNet and MobileNet/EfficientNet layer-group specs.
- Every number in the docs traces to a file in `data/results/`.
- Instructor guide maps to the 120-minute clock; slides revisit the freeze/trainable diagram
  at every block.

## Assumptions

- Target directory `/Users/balakrishna/Training/transfer-learning` starts empty; `git init` here.
- Colab badges point at `github.com/baluragala/transfer-learning`.
- Network is available once for `pip install torch` and the initial dataset download.
