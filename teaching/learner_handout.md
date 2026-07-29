# Learner Handout — Transfer Learning (C7-W1-S2)

**Take-home reference for the 120-minute session.** Keep this next to the six notebooks and
the `transfer_learning` package.

> **The one idea to remember:**
> *Pre-trained weights are a fragile asset you are borrowing. What you freeze, how fast you
> learn, and when you stop either preserve them or destroy them — downloading the model is the
> easy part.*

**How to read each block:** **WHY** it matters → **WHAT** the concept and trade-offs are →
**HOW** to do it. Watch for the recurring question **"What happens if you get this decision
wrong?"** — the answer is the failure mode you must guard against.

**Every number in this handout was measured**, not quoted from a paper. Regenerate them all
with `python scripts/run_benchmarks.py`; they land in `data/results/*.json`.
*(Recorded on: mps (Apple Silicon GPU), torch 2.13.0, seed 42.)*

---

## The mental model — keep this in view

```
   image ──▶ [ BACKBONE ] ──▶ feature vector ──▶ [ HEAD ] ──▶ class scores
              conv layers        512 numbers       1 linear layer
             "what visual                        "which of MY
              structure?"                          classes?"

              ↑ REUSABLE — this is what you came for
                                                   ↑ NEVER reusable — hard-wired
                                                     to 1000 ImageNet classes

                    ┌─────────────────────────────┐
   input image ───▶ │  stem    ❄️  edges, colour   │  most general,
                    │  layer1  ❄️  textures        │  transfers everywhere
                    │  layer2  ❄️  texture combos  │
                    │  layer3  ❄️  object parts    │
                    │  layer4  ❄️  class-specific  │  most ImageNet-specific
                    ├─────────────────────────────┤
                    │  head    🔥  YOUR classes    │  always random, always trained
                    └─────────────────────────────┘
                            ❄️ frozen   🔥 trainable
```

**The cause→effect chain:**
`unfrozen backbone + head-sized learning rate → catastrophic forgetting → worse than doing nothing`

**Setup reminder:** everything runs on CPU, no API keys, no GPU required. The device is
auto-detected (CUDA → MPS → CPU). With no network, `dataset="synthetic"` works everywhere.

---

## Block 1 — Fundamentals *(Notebooks 01–02)*

**WHY.** You have 244 images and a network with 11.2M parameters. That is not a hard problem,
it is an *ill-posed* one. But those parameters are not really about ImageNet classes — they
encode edges, textures and object parts common to nearly all natural images. Someone already
paid the 1.28M-image bill to learn them.

**WHAT.** A pre-trained classifier = **reusable backbone** + **disposable head**. Every recipe
begins the same way: keep the backbone, throw away the head. Recipes differ only in how much of
the backbone they then allow to change.

**The measured motivation** (hymenoptera, 244 train / 153 val, 6 epochs, identical seed):

| Strategy | Trainable params | % of model | Val accuracy |
|---|---|---|---|
| from scratch (random init) | 11,177,538 | 100% | 0.6601 |
| **frozen backbone + new head** | **1,026** | **0.009%** | **0.9150** |

The frozen model wins by **25.5 points** while
training 0.009% of the parameters.

**What if you get this wrong?** If your instinct is "more trainable parameters = better model",
you will default to full fine-tuning, and on small data that instinct costs accuracy. Capacity
only helps when you have the data to constrain it.

### The ResNet-18 parameter distribution — why the freeze line matters

| Group | Params | Learns |
|---|---|---|
| `stem` | 9,536 | edges, colour blobs — near-universal |
| `layer1` | 147,968 | simple textures |
| `layer2` | 525,568 | texture combinations |
| `layer3` | 2,099,712 | object parts |
| **`layer4`** | **8,393,728** | class-specific composition |
| `head` | 1,026 | YOUR classes |

**`layer4` alone holds 75% of the network.** Moving the freeze line one notch is never a small
change.

### The 30-second diagnostic: is my domain near or far?

Run every image through the frozen backbone, then assign each to the nearest class-mean feature
vector — **no training at all**:

| Dataset | Domain | Chance | Nearest-centroid acc | Lift over chance |
|---|---|---|---|---|
| hymenoptera | near | 0.50 | 0.9631 | **0.926** |
| EuroSAT | far | 0.10 | 0.8110 | **0.790** |

> **Compare lift, not raw accuracy.** 0.81 on 10 classes
> is a very different result from 0.96 on 2, because
> the chance levels differ by 5x.

```python
from transfer_learning import experiments
experiments.compare_domains(("hymenoptera", "eurosat"))
```

---

## Block 2 — Partial retraining *(Notebooks 03–04)*

**WHY.** Keep every learned feature exactly as it is; learn only how to combine them into your
classes. It **cannot** destroy the pre-trained features — they never receive a gradient — needs
very little data, runs in seconds, and gives you the **baseline number any fancier approach must
beat.**

### The five steps

```python
import torch, torch.nn as nn, torchvision

# 1. Load the pre-trained model
model = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.DEFAULT)

# 2. Freeze the backbone FIRST
for p in model.parameters():
    p.requires_grad = False

# 3. THEN replace the head (new layers default to requires_grad=True)
model.fc = nn.Linear(model.fc.in_features, num_classes)

# 4. Optimizer over ONLY the trainable parameters
trainable = [p for p in model.parameters() if p.requires_grad]
optimizer = torch.optim.AdamW(trainable, lr=1e-3)

# 5. VERIFY the freeze took effect
from transfer_learning import models
models.print_trainable_summary(model)   # → trainable=1,026 (0.0%)
```

### ⚠️ Silent failure #1 — the ordering bug

```python
# BROKEN — freezes the head too. No error. Loss never moves. Chance accuracy.
model.fc = nn.Linear(512, 2)
for p in model.parameters():
    p.requires_grad = False
```

`requires_grad = False` **never raises**. The parameter count is the only honest detector — which
is why step 5 is not optional. This is not a contrived example: it is exactly what you get when
you freeze in one cell and then re-run an earlier cell that rebuilds the head.

### ⚠️ Silent failure #2 — BatchNorm statistics

BatchNorm holds two **parameters** (weight, bias) and two **buffers** (`running_mean`,
`running_var`). `requires_grad` applies to the first pair and **does nothing to the second**. In
train mode the buffers update on *every forward pass*, with no gradient involved.

**Is that bad? It depends** — and this is the part most tutorials get wrong. Identical
frozen-backbone runs, differing only in whether BN statistics were frozen:

| Dataset | BN frozen | BN adapting | Δ |
|---|---|---|---|
| hymenoptera (near) | 0.9020 | 0.9216 | +2.0 pts |
| EuroSAT (far) | 0.6760 | 0.8490 | **+17.3 pts** |

Letting the statistics adapt **helped on both datasets** — modestly on the near domain,
substantially on the far one. It is **free domain adaptation**: recalibrating to your data's
brightness and contrast distribution, at zero trainable parameters and with no gradient.

**So the danger is not that adapting is bad — here it was better.** The danger is that it is
**invisible**: identical parameter counts, a different model, a "frozen baseline" that is not
actually frozen, and results that shift when you change batch size (small batches → noisy
statistics). Make it an explicit decision and report which way you chose.

```python
freezing.set_trainable(model, "head", freeze_bn_stats=True)   # clean frozen baseline
freezing.set_trainable(model, "head", freeze_bn_stats=False)  # free domain adaptation
```

> Re-apply after every `model.train()` — `.train()` walks the whole tree and puts BN back into
> training mode. `train.train_model()` does this for you each epoch.

### The freezing grammar

| spec | trains | ResNet-18 trainable |
|---|---|---|
| `"head"` | classifier only | 1,026 (0.01%) |
| `"layer4+"` | deepest block + head | 8,394,754 (75.1%) |
| `"layer3+"` | last two blocks + head | 10,494,466 (93.9%) |
| `"all"` | everything | 11,177,538 (100%) |

### The fast path — a frozen backbone is a *preprocessor*

A frozen backbone produces the **same output in epoch 1 and epoch 30**. Extract features once,
cache them, train the head on the cached vectors:

```python
from transfer_learning import pipeline
result = pipeline.linear_probe("hymenoptera", epochs=60)
```

With a frozen backbone, "deep learning" has collapsed into **logistic regression on 512
numbers**. Trade-off: cached features **cannot be augmented** (the random crop gets frozen too).

### 🔑 The verdict flips between datasets

| Strategy | hymenoptera *(near, 244 imgs)* | EuroSAT *(far, 2,000 imgs, 10 cls)* |
|---|---|---|
| from scratch | 0.6601 | 0.7190 |
| frozen (head) | **0.9150** | 0.6940 ← *worst* |
| partial (layer4+) | **0.9477** ← *best* | 0.8400 |
| full (naive LR) | 0.8366 ← *below frozen* | 0.8830 |
| full (safe LR) | 0.9346 | **0.9180** ← *best* |

**Read this carefully — almost everything inverts.**
- Near domain: freezing wins; naive full fine-tuning lands **below** the frozen baseline.
- Far domain: freezing is the **worst** transfer strategy — beaten even by training from scratch,
  because ImageNet features are a poor fit for overhead imagery.

**The lesson is not "freeze" or "fine-tune".** The same naive setting is catastrophic in one
regime and nearly optimal in the other. That is why you need a decision procedure, not a rule.

### The other axis — how much data?

EuroSAT, frozen backbone, accuracy vs images per class:

| imgs/class | n_train | val accuracy |
|---|---|---|
| 5 | 50 | 0.7373 |
| 10 | 100 | 0.7916 |
| 25 | 250 | 0.8474 |
| 50 | 500 | 0.8736 |
| 100 | 1000 | 0.8827 |
| 200 | 2000 | 0.8976 |

The curve climbs, then **flattens**. Past the plateau more data cannot help, because the limit is
no longer how well you can fit a linear head — it is that **the features do not encode what
separates your classes.**

> **A flattening frozen-accuracy curve is your empirical signal to unfreeze.** Not a hunch — a
> plateau you can point at.

---

## Block 3 — Full fine-tuning *(Notebook 05)*

**WHEN it's justified — all four, not any one:**
1. Your domain is **far** from ImageNet.
2. You have **enough data** (thousands per class, not hundreds).
3. Frozen and partial baselines have **plateaued** — measured, not assumed.
4. You can **afford the compute**.

### Catastrophic forgetting, mechanically

```
1. You attach a randomly initialised head.
2. Its predictions are garbage → the loss is at its maximum.
3. Backprop produces LARGE gradients — large because the HEAD is random,
   not because the backbone is wrong.
4. Those gradients flow back into the backbone.
5. At a head-sized LR (1e-3), the backbone takes large steps AWAY from
   features that took 1.28M images to learn.
6. By the time the head is sensible, the features are overwritten.
```

**The damage happens in the first few dozen steps**, before the model has learned anything about
your task. Every safeguard targets that window.

### The measured LR sweep — hymenoptera, fully unfrozen, head LR fixed at 1e-3

Frozen baseline for reference: **0.9150**. Chance: 0.50.

| backbone LR | val accuracy | feature drift | |
|---|---|---|---|
| `0.01` | 0.4902 | 0.472 | **below** frozen baseline |
| `0.001` | 0.8366 | 0.500 | **below** frozen baseline |
| `0.0001` | 0.9412 | 0.250 | beats frozen baseline |
| `1e-05` | 0.9346 | 0.188 | beats frozen baseline |
| `1e-06` | 0.9150 | 0.188 | beats frozen baseline |

- At `1e-2` the model sits at chance on a **binary** problem — the network was destroyed.
- At `1e-3` — the naive default, same as the head — it lands **below** the frozen baseline.
- The optimum is `1e-4`, a factor of 10 below the head.
- At `1e-6` it converges back to the frozen baseline: **a backbone that barely moves is a frozen
  backbone.**

### The same sweep on the far domain — EuroSAT

Frozen baseline: **0.6940**. Chance: 0.10.

| backbone LR | val accuracy | feature drift |
|---|---|---|
| `0.01` | 0.5650 | 0.616 |
| `0.001` | 0.8830 | 0.626 |
| `0.0001` | 0.9530 | 0.517 |
| `1e-05` | 0.9240 | 0.439 |
| `1e-06` | 0.8620 | 0.422 |

The optimum sits at a **higher** learning rate, and even poor choices comfortably beat the frozen
baseline. When the pre-trained features are genuinely wrong for your data, there is less to
protect and more to gain. **The safeguards are insurance whose premium is worth paying in
proportion to how good your starting features already are.**

### Feature drift is neutral

| | near domain | far domain |
|---|---|---|
| frozen | drift 0.000 → 0.9150 | drift 0.000 → 0.6940 |
| full (naive LR) | drift 0.500 → **0.8366** | drift 0.626 → **0.8830** |

Near: high drift = failure. Far: high drift = success. The question is never *"did the backbone
change?"* but **"did the features need to change?"**

### The safeguards

| Safeguard | Prevents |
|---|---|
| **Discriminative LRs** | head-sized gradients reaching the backbone |
| **LR warmup** | the first, largest, least-informed steps at full LR |
| **Layer-wise LR decay** | disturbing early layers — the most general features |
| **Gradual unfreezing** | exposing the backbone before the head has settled |
| **Early stopping + restore-best** | shipping an overfit final epoch |
| **Gradient clipping** | one bad batch producing an enormous update |

```python
optimizer = AdamW([
    {"params": head_params,     "lr": 1e-3},   # random → learn fast
    {"params": backbone_params, "lr": 1e-5},   # excellent → barely move
])
```

### Does gradual unfreezing rescue a bad learning rate? **No.**

A tempting intuition: if the damage happens when the backbone first meets a random head's
gradients, then *delaying* that exposure should be enough — no need to touch the LR. Measured
over 10 epochs (head → `layer4+` at ep 4 → `layer3+` at ep 7):

| Run | backbone LR | final | best | best epoch | feature drift |
|---|---|---|---|---|---|
| all-at-once | 1e-3 | 0.6275 | 0.8366 | 6 | 0.515 |
| gradual | 1e-3 | 0.6863 | 0.8824 | **3** | 0.488 |
| **gradual + discriminative LR** | **1e-5** | **0.8366** | **0.8889** | 4 | **0.005** |

Look at the gradual-naive run's **best epoch: 3** — that
is *before its first unfreeze*, while it was still training the head alone. At a 1e-3 backbone LR,
unfreezing never helped at any point in the run. Its validation loss explodes by orders of
magnitude after each unfreeze while *training* accuracy keeps climbing — the signature of a
backbone being rewritten into something that fits the training set and generalises worse.

The third row is the payoff: same schedule, backbone LR 100× lower → stable, and feature drift of
**0.005**, meaning the
backbone was essentially preserved while the head did the work.

> **Gradual unfreezing is a complement to a correct learning rate, not a substitute for one.**
> It controls *when* the backbone is exposed; the learning rate controls *how hard it is hit*.
> Get the second wrong and the first only postpones the damage.

> **All three runs peaked before their final epoch.** That is the argument for `patience` +
> `restore_best=True` in a single table — the good model existed every time, and two of three
> runs discarded it.

> **Gotcha:** when the trainable set changes you **must rebuild the optimizer**. It captured its
> parameter list at construction, so newly unfrozen parameters are never updated no matter what
> `requires_grad` says.

---

## The decision framework

```
                        SMALL dataset                 LARGE dataset
                 ┌────────────────────────────┬────────────────────────────┐
 NEAR domain     │  FREEZE the backbone.      │  Fine-tune layer4+.        │
 (ImageNet-like) │  Train the head only.      │  Discriminative LRs        │
                 │  Linear probe is enough.   │  (head 10-100x backbone).  │
                 │  ← ants/bees               │                            │
                 ├────────────────────────────┼────────────────────────────┤
 FAR domain      │  Freeze early blocks,      │  FULL fine-tune.           │
 (satellite,     │  train layer3+ / layer4+.  │  Low backbone LR + warmup  │
  medical, …)    │  Augment hard.             │  + layer-wise decay.       │
                 │                            │  ← EuroSAT                 │
                 └────────────────────────────┴────────────────────────────┘
```

**Placing your own dataset — three cheap measurements:**
1. **Nearest-centroid accuracy** on frozen features → near or far? *(30s, no training)*
2. **Frozen accuracy vs dataset size** → has the curve flattened?
3. **The frozen baseline itself** → *record it.* Nothing you try later means anything without it.

---

## Debugging a bad run

```
disappointing val accuracy
   │
   ├─ Below your FROZEN baseline?
   │     ├─ YES → measure feature drift
   │     │        ├─ drift HIGH → CATASTROPHIC FORGETTING
   │     │        │               fix: backbone LR ÷100, warmup, gradual unfreeze
   │     │        └─ drift LOW  → optimisation problem
   │     │                        fix: head LR, more epochs, was the head reinitialised?
   │     └─ NO  → train/val gap large?
   │              ├─ YES → OVERFITTING → freeze more, augment, early stop
   │              └─ NO  → did val peak then decline?
   │                       └─ YES → trained past the good model
   │                                fix: early stopping + restore_best
   │
   └─ Still stuck? The silent failures:
        · trainable_summary() — did the freeze take effect?
        · BatchNorm — are the running stats doing what you think?
        · head — reinitialised for YOUR class count?
```

```python
from transfer_learning import evaluate
print(evaluate.diagnose(history, baseline_acc=frozen_baseline, drift=feature_drift))
```

---

## Cheat sheet

```python
import transfer_learning as tl
from transfer_learning import data, models, freezing, features, train, evaluate
from transfer_learning import safeguards, experiments, viz, pipeline
from transfer_learning.config import RunConfig
from transfer_learning.pipeline import TransferLearningRun

tl.hello()                                    # torch version + device
tl.set_seed(42)                               # every comparison depends on this

# --- data ----------------------------------------------------------------
bundle = data.load_dataset("hymenoptera", image_size=160)          # near domain
bundle = data.load_dataset("eurosat", image_size=112,              # far domain
                           train_subset=200, val_subset=100)
bundle = data.load_dataset("synthetic")                            # no network needed
train_loader, val_loader = data.get_dataloaders(bundle, batch_size=32)

# --- model + freezing ----------------------------------------------------
model = models.build_model("resnet18", bundle.num_classes, pretrained=True, seed=42)
print(freezing.describe_groups(model))                    # the hierarchy + param counts
freezing.set_trainable(model, "layer4+", freeze_bn_stats=True)
models.print_trainable_summary(model)                     # ALWAYS verify

# --- discriminative learning rates ---------------------------------------
groups = freezing.param_groups(model, head_lr=1e-3, backbone_lr=1e-5, layer_decay=0.75)
print(freezing.describe_param_groups(groups))
optimizer = safeguards.build_optimizer(groups, "adamw")

# --- one configured run, end to end --------------------------------------
cfg = RunConfig(name="partial", dataset="hymenoptera", trainable="layer4+",
                epochs=6, head_lr=1e-3, backbone_lr=1e-5,
                warmup_epochs=1, patience=3, restore_best=True)
trace = TransferLearningRun(cfg).execute()
print(trace.show())                                       # the glass box
trace.save("data/results/my_run.json")

# --- the fast path (frozen backbone only) --------------------------------
result = pipeline.linear_probe("eurosat", epochs=60, train_subset=200)

# --- measuring ------------------------------------------------------------
snapshot = models.snapshot_backbone(model)                # BEFORE training
evaluate.weight_drift(model, snapshot)                    # params only; frozen → exactly 0.0
evaluate.bn_stat_drift(model, snapshot)                   # BN buffers, moved without gradients
evaluate.feature_drift(model, reference_model, val_loader)
evaluate.diagnose(history, baseline_acc=..., drift=...)

# --- comparisons ----------------------------------------------------------
experiments.compare_strategies("hymenoptera")
experiments.compare_learning_rates("eurosat", backbone_lrs=(1e-3, 1e-4, 1e-5))
experiments.compare_domains(("hymenoptera", "eurosat"))
experiments.compare_data_sizes("eurosat", sizes=(10, 25, 50, 100, 200))
```

---

## Glossary

| Term | Meaning |
|---|---|
| **Backbone** | The convolutional feature extractor. Everything but the classifier. Reusable. |
| **Head** | The final classifier layer. Hard-wired to a class list — never reusable. |
| **Feature extraction** | Freeze the whole backbone, train only the head. |
| **Linear probe** | Feature extraction done on cached features. Same model, ~20-100x faster. |
| **Partial retraining** | Freeze early layers, retrain later ones + head. |
| **Full fine-tuning** | Every parameter trainable. Needs safeguards. |
| **Catastrophic forgetting** | Updates destroy pre-trained features; result is worse than frozen. |
| **Feature drift** | Cosine distance between a reference backbone's features and the current one's. |
| **Weight drift** | Relative L2 change in **parameters** per layer group. A frozen group must read exactly 0.0. |
| **BN stat drift** | Relative change in BatchNorm **buffers** — moves without any gradient. |
| **Discriminative LR** | Different learning rates per depth; head ≫ backbone. |
| **Layer-wise LR decay** | LR shrinks the shallower you go (e.g. ×0.75 per group). |
| **Gradual unfreezing** | Release groups on a schedule, deepest first. |
| **Warmup** | Ramp the LR from ~0 over the first epochs. |
| **Domain gap** | How far your data sits from the pre-training data — in content *and* resolution. |

---

## Self-check

1. Why do the head and the backbone need different learning rates?
2. You froze every parameter. Name a way the backbone can still change.
3. Your fine-tuned model scores below the frozen baseline. What do you measure next, and what do
   the two possible answers tell you to do?
4. Why does moving the freeze line from `head` to `layer4+` change the trainable percentage so
   dramatically in a ResNet-18?
5. Your frozen-backbone accuracy has plateaued as you add data. What does that mean?
6. Does freezing the backbone make *inference* faster? Why or why not?
7. What is the one number you must record before trying any fancier strategy?

*(Answers: notebooks 01–06, and `teaching/solutions/solutions.md`.)*

---

## Further reading

- **PyTorch** — *Transfer Learning for Computer Vision* tutorial (the ants/bees dataset used here)
- **Keras** — *Transfer learning & fine-tuning* guide
- **Stanford CS231n** — Transfer Learning notes (the origin of the near/far × small/large matrix)
- Yosinski et al. (2014), *How transferable are features in deep neural networks?* — the
  systematic layer-by-layer study behind everything in `freezing.py`
