# Transfer Learning — C7-W1-S2

A complete, hands-on teaching package for the 120-minute live session
**"Transfer Learning"**. It teaches transfer learning as a **sequence of engineering
decisions** — what to freeze, how fast to learn, when to stop — following a
**WHY → WHAT → HOW** pedagogy, with the recurring question
*"What happens if you get this decision wrong?"*

> **The one takeaway:** *Pre-trained weights are a fragile asset you are borrowing.
> What you freeze, how fast you learn, and when you stop either preserve them or
> destroy them — downloading the model is the easy part.*

**The cause→effect chain the session keeps returning to:**
`unfrozen backbone + head-sized learning rate → catastrophic forgetting → worse than doing nothing`

---

## What's in the box

```
transfer-learning/
├── transfer_learning/         # Reusable PyTorch package — the single source of truth
│   ├── config.py              #   device auto-detect (CUDA/MPS/CPU), seeding, RunConfig
│   ├── data.py                #   hymenoptera (near domain) · EuroSAT (far) · synthetic (offline)
│   ├── models.py              #   pre-trained backbones, head surgery, trainable_summary()
│   ├── freezing.py            # ★ the core: layer groups, freeze grammar, BN handling,
│   │                          #   discriminative LRs, gradual unfreezing
│   ├── safeguards.py          # ★ warmup, layer-wise decay, early stopping, clipping
│   ├── features.py            #   frozen backbone as a cached preprocessor (the fast path)
│   ├── train.py               #   instrumented training loop (grad norms, per-epoch timing)
│   ├── evaluate.py            #   metrics + weight/BN/feature drift + diagnose()
│   ├── experiments.py         #   strategy / LR / domain / data-size comparisons
│   ├── viz.py                 #   plots that carry the arguments
│   └── pipeline.py            #   TransferLearningRun + RunTrace (the glass box)
├── notebooks/                 # 6 Colab-compatible notebooks, one per agenda block
│   ├── 01_why_transfer_learning.ipynb        (15 min · conceptual)
│   ├── 02_what_pretrained_models_know.ipynb  (15 min · concept + demo)
│   ├── 03_partial_retraining.ipynb           (30 min · GUIDED PRACTICE)
│   ├── 04_choosing_what_to_freeze.ipynb      (30 min · GUIDED PRACTICE)
│   ├── 05_full_fine_tuning.ipynb             (20 min · demonstration)
│   └── 06_decision_framework.ipynb           (10 min · demonstration + debugging)
├── data/
│   ├── cache/                 # datasets + feature caches (downloaded on first use, gitignored)
│   └── results/*.json         # RECORDED benchmark runs — every number in every doc comes from here
├── slides/transfer_learning.html   # Self-contained reveal.js deck with speaker notes
├── teaching/
│   ├── instructor_guide.md    # Minute-by-minute run sheet for the 120-minute clock
│   ├── learner_handout.md     # Take-home reference, cheat sheet, glossary
│   ├── exercises.md           # Graded practice (⭐/⭐⭐/⭐⭐⭐) + capstone
│   └── solutions/solutions.md # Worked solutions
├── scripts/
│   ├── setup.sh · setup.ps1   # one-shot venv + Jupyter kernel
│   ├── prefetch_data.py       # ⚠️ run before class — venue-wifi insurance
│   └── run_benchmarks.py      # regenerate every number in every document
└── requirements.txt · .gitignore · docs/superpowers/specs/
```

---

## Local setup with a virtual environment (recommended)

You need **Python 3.9+**. Everything runs on **CPU** — no GPU required.

### Option A — one-shot setup script

| OS | Command |
|----|---------|
| **macOS / Linux** | `bash scripts/setup.sh` |
| **Windows (PowerShell)** | `powershell -ExecutionPolicy Bypass -File scripts\setup.ps1` |

Creates `.venv/`, installs `requirements.txt` plus JupyterLab, and registers a
**"Python (Transfer Learning)"** Jupyter kernel.

### Option B — manual steps (same result)

**macOS / Linux**
```bash
python3 -m venv .venv                 # 1. create the virtual environment
source .venv/bin/activate             # 2. activate it  (prompt shows (.venv))
python -m pip install --upgrade pip   # 3. upgrade pip
pip install -r requirements.txt       # 4. install dependencies (torch is ~2 GB)
pip install jupyterlab ipykernel      # 5. for local notebooks
python scripts/prefetch_data.py       # 6. download datasets + weights
jupyter lab                           # 7. open notebooks/01_why_transfer_learning.ipynb
```

**Windows — PowerShell**
```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install jupyterlab ipykernel
python scripts\prefetch_data.py
jupyter lab
```
> If PowerShell blocks activation, run once:
> `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, then retry.

### Everyday use

| Action | macOS / Linux | Windows (PowerShell) |
|--------|---------------|----------------------|
| **Activate** | `source .venv/bin/activate` | `.\.venv\Scripts\Activate.ps1` |
| **Deactivate** | `deactivate` | `deactivate` |
| Run notebooks | `jupyter lab` → kernel **Python (Transfer Learning)** | same |
| Smoke test | `python -c "import transfer_learning as tl; tl.hello()"` | same |

---

## ⚠️ Before you teach: prefetch

```bash
python scripts/prefetch_data.py --features
```

Downloads both datasets (~140 MB), ImageNet weights (~45 MB), and builds the frozen-feature
caches. **Thirty learners pulling this simultaneously over conference wifi will cost you the
first fifteen minutes of the session.**

**No network at all?** Every notebook accepts `dataset="synthetic"` — procedurally generated,
needs nothing. The absolute numbers differ; every mechanism behaves identically.

---

## Quick start (Google Colab)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/baluragala/transfer-learning/blob/main/notebooks/01_why_transfer_learning.ipynb)
&nbsp; ← start here. Every notebook has its own badge.

Run the **first cell (bootstrap)** — it installs dependencies, clones the repo, and makes
`transfer_learning` importable. No API keys, no configuration. *(Fork and change the one
`REPO_URL` line if you host your own copy.)*

---

## The 30-second demo

```python
from transfer_learning import RunConfig, TransferLearningRun

trace = TransferLearningRun(RunConfig(
    name="frozen", dataset="hymenoptera", trainable="head", epochs=5
)).execute()

print(trace.show())        # glass box: what was frozen, at which LRs, what drifted
trace.save("data/results/my_run.json")
```

`trainable` accepts `"head"` · `"layer4+"` · `"layer3+"` · `"all"` · `"none"` — the freeze line
as a string you can log, store and compare.

---

## Results you'll reproduce

**Every number in this repo is measured**, recorded to `data/results/*.json` by
`scripts/run_benchmarks.py`. Nothing is quoted from a paper or typed by hand — the slides and
teaching docs read these files at build time. *(Recorded on mps (Apple Silicon GPU), torch 2.13.0, seed 42.)*

### 1. Transfer learning's value, quantified

hymenoptera (ants vs bees), 244 train images, 6 epochs, identical seed:

| Strategy | Trainable params | Val accuracy |
|---|---|---|
| from scratch | 11,177,538 (100%) | 0.6601 |
| **frozen backbone + new head** | **1,026 (0.009%)** | **0.9150** |

The model training **10,000× fewer parameters** wins by
**25 points.**

### 2. The verdict flips between domains

| Strategy | hymenoptera *(near, 244 imgs)* | EuroSAT *(far, 2,000 imgs, 10 cls)* |
|---|---|---|
| from scratch | 0.6601 | 0.7190 |
| frozen (head) | **0.9150** | 0.6940 ← *worst* |
| partial (layer4+) | **0.9477** ← *best* | 0.8400 |
| full (naive LR) | 0.8366 ← *below frozen* | 0.8830 |
| full (safe LR) | 0.9346 | **0.9180** ← *best* |

On the near domain, freezing wins and naive full fine-tuning lands **below** it. On the far
domain, freezing is the **worst** transfer strategy — beaten even by training from scratch.
**The same naive setting is catastrophic in one regime and nearly optimal in the other.** That is
the argument for a decision procedure rather than a rule of thumb.

### 3. Catastrophic forgetting, as a curve

hymenoptera, backbone fully unfrozen, head LR fixed at 1e-3, **only the backbone LR varies**:

| backbone LR | val accuracy | |
|---|---|---|
| `1e-2` | 0.4902 | at chance on a binary problem — **destroyed** |
| `1e-3` | 0.8366 | the naive default — **below** the frozen baseline |
| `1e-4` | **0.9412** | optimum |
| `1e-5` | 0.9346 | |
| `1e-6` | 0.9150 | converges to the frozen baseline — barely moving *is* frozen |

Regenerate everything:

```bash
python scripts/run_benchmarks.py            # all (~11 min on an M-series GPU)
python scripts/run_benchmarks.py --list     # see what's available
python scripts/run_benchmarks.py lr-sweep-near
```

---

## The decision framework learners leave with

```
                        SMALL dataset                 LARGE dataset
                 ┌────────────────────────────┬────────────────────────────┐
 NEAR domain     │  FREEZE the backbone.      │  Fine-tune layer4+.        │
 (ImageNet-like) │  Train the head only.      │  Discriminative LRs        │
                 │  ← ants/bees               │  (head 10-100x backbone).  │
                 ├────────────────────────────┼────────────────────────────┤
 FAR domain      │  Freeze early blocks,      │  FULL fine-tune.           │
 (satellite,     │  train layer3+ / layer4+.  │  Low backbone LR + warmup  │
  medical, …)    │  Augment hard.             │  + layer-wise decay.       │
                 │                            │  ← EuroSAT                 │
                 └────────────────────────────┴────────────────────────────┘
```

**Placing a new dataset — three cheap measurements:**
1. Nearest-centroid accuracy on frozen features → near or far? *(30s, no training)*
2. Frozen accuracy vs dataset size → has the curve flattened?
3. The frozen baseline itself → **record it.** Nothing later means anything without it.

---

## How to teach with this (pedagogy)

Every block runs **WHY** (motivation + *"what if you get this wrong?"*) → **WHAT** (concepts,
trade-offs, failure modes) → **HOW** (explicit PyTorch, written out longhand — the session is
about *which parameters move*, so a loop you can read beats a tidier abstraction).

Threaded throughout: **predict-before-run** cells, **output comparisons** across freezing
strategies and learning rates, and the closing **debug-a-bad-run** workflow. Two failures are
triggered deliberately, because they are silent in practice:

- **The ordering bug** — freeze after replacing the head and you freeze the head too. No error,
  loss never moves.
- **The BatchNorm question** — running statistics are *buffers*, so `requires_grad` does not touch
  them. Measured on both domains, letting them adapt **helps** on a far domain. It's a decision to
  make explicitly, not a precaution to apply blindly.

- **Instructors:** start with `teaching/instructor_guide.md` (minute-by-minute) and project
  `slides/transfer_learning.html` (press **S** for speaker notes).
- **Learners:** work `notebooks/` in order, keep `teaching/learner_handout.md` open, practise with
  `teaching/exercises.md`.

---

## Troubleshooting

**`No module named '_lzma'` when importing torchvision.** Your Python was built without the xz
library — common with pyenv on macOS. Fix with `brew install xz` and rebuild that Python version,
or use Homebrew's `python3`:
```bash
PYTHON=/opt/homebrew/bin/python3 bash scripts/setup.sh
```

**Training is slow.** Confirm the device with `tl.hello()`. Wherever the backbone is frozen, use
the cached-feature fast path — it is the identical model with the backbone run once instead of
once per epoch:
```python
from transfer_learning import pipeline
pipeline.linear_probe("hymenoptera", epochs=60)
```

**Force CPU** (e.g. for a fair timing comparison): `TL_DEVICE=cpu python ...`

**Dataset download fails.** Use `dataset="synthetic"` — no network needed.

---

## Additional reading

- PyTorch — *Transfer Learning for Computer Vision* tutorial (source of the ants/bees dataset)
- Keras — *Transfer learning & fine-tuning* guide
- Stanford CS231n — Transfer Learning notes (origin of the near/far × small/large matrix)
- Yosinski et al. (2014), *How transferable are features in deep neural networks?* — the
  systematic layer-by-layer study behind `freezing.py`

**Datasets.** Hymenoptera via the PyTorch tutorial distribution. EuroSAT (Helber et al.) via
`torchvision.datasets.EuroSAT`, Sentinel-2 imagery, CC-BY-4.0.
