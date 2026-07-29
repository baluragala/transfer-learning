# Transfer Learning — Practice Exercises

**Session:** C7-W1-S2 · **Duration:** 120 minutes · **Package:** `transfer_learning`
**Datasets:** hymenoptera (near domain) · EuroSAT (far domain) · synthetic (offline)

---

## The one idea to hold in your head

> **Pre-trained weights are a fragile asset you are borrowing. What you freeze, how fast you
> learn, and when you stop either preserve them or destroy them.**

Every exercise below turns exactly one knob and asks you to **predict the effect first**, then
measure it. Being wrong on a prediction is where the learning happens — a prediction you got
right taught you nothing you did not already know.

The decisions, and the failure waiting behind each:

```
  load pre-trained ──▶ FREEZE LINE ──▶ LEARNING RATES ──▶ SAFEGUARDS ──▶ train ──▶ diagnose
                           │                 │                 │
                    too much: ceiling   same LR for      none: overfit,
                    too little: forget  head+backbone    ship the wrong epoch
                                        → forgetting
```

---

## How to use this document

- Exercises are graded: **⭐ warm-up · ⭐⭐ core · ⭐⭐⭐ challenge.** Do ⭐ and ⭐⭐ in order.
- Every exercise has a **Task**, a **Predict first** prompt, a **Hint**, and a
  **What you should observe**. Do not skip *Predict first*.
- Worked solutions with runnable code are in `solutions/solutions.md`. Try before you peek.
- **Everything runs on CPU.** If a full-training exercise is slow, use the cached-feature fast
  path (`pipeline.linear_probe`) wherever the backbone is frozen — it is the identical model.

### Shared setup (run once at the top of your notebook)

```python
import transfer_learning as tl
from transfer_learning import config, data, models, freezing, features, train, evaluate
from transfer_learning import safeguards, experiments, viz, pipeline
from transfer_learning.config import RunConfig
from transfer_learning.pipeline import TransferLearningRun

tl.hello()                       # torch version + device
config.set_seed(42)              # every comparison below depends on this

# The two datasets that make the session's argument
near = data.load_dataset("hymenoptera", image_size=160)
far  = data.load_dataset("eurosat", image_size=112, train_subset=200, val_subset=100)
print(near.describe())
print(far.describe())
```

> **No network?** Every exercise accepts `dataset="synthetic"`, which is generated on the fly.
> The numbers will differ but every mechanism behaves the same.

---

# Part 1 — Fundamentals

### ⭐ 1.1 — Read the anatomy of a pre-trained model

**Task.** Load a pre-trained ResNet-18 and answer, from code rather than memory:
1. How many parameters in total?
2. How many in `layer4` alone? What percentage is that?
3. How many in the head for a 2-class problem?
4. What is the feature dimension the head consumes?

**Predict first.** Guess the `layer4` percentage before running. Most people guess 20–30%.

**Hint.** `freezing.describe_groups(model, "resnet18")` and `models.feature_dim(model)`.

**What you should observe.** `layer4` holds the large majority of the network. This is why
moving the freeze line one notch deeper is not a small change.

---

### ⭐ 1.2 — The from-scratch control

**Task.** Train ResNet-18 from random weights (`pretrained=False`) on hymenoptera for 6 epochs.
Then train the same architecture with a frozen pre-trained backbone and a fresh head. Same
seed, same epochs, same learning rate.

**Predict first.** Write down both accuracies. Which trains more parameters? Which wins?

**Hint.**
```python
cfg = RunConfig(name="scratch", dataset="hymenoptera", pretrained=False,
                trainable="all", epochs=6, patience=None)
```

**What you should observe.** The model training ~0.01% of the parameters beats the one
training 100% of them, by a wide margin. **Never report a transfer-learning number without
this control** — it is the only thing that shows the pre-training did any work.

---

### ⭐⭐ 1.3 — How much does the backbone already know?

**Task.** Extract frozen features for both datasets. For each, compute the **nearest-centroid
accuracy** — assign every image to the nearest class-mean feature vector, with **no training
at all**.

**Predict first.** hymenoptera has 2 classes (chance 50%), EuroSAT has 10 (chance 10%).
Predict both. Then: which dataset's features are *closer to solved*?

**Hint.** `features.feature_separability(feats, labels)`. Compare `lift_over_chance`, not raw
accuracy — 83% on 10 classes is a much stronger result than 83% on 2.

**What you should observe.** The near-domain dataset is nearly solved before you train
anything. This 30-second check tells you which half of the decision matrix you are in.

---

# Part 2 — Partial retraining

### ⭐ 2.1 — Find the silent freeze bug

**Task.** Two functions, differing only in the order of two statements:

```python
def a():
    m = resnet18(weights=...); 
    for p in m.parameters(): p.requires_grad = False
    m.fc = nn.Linear(512, 2)
    return m

def b():
    m = resnet18(weights=...)
    m.fc = nn.Linear(512, 2)
    for p in m.parameters(): p.requires_grad = False
    return m
```

Without running: which one trains nothing? Then verify with `models.trainable_summary()`.

**Predict first.** Which is broken, and *what would you see* if you trained it for 10 epochs?

**What you should observe.** `b` freezes the head too and trains nothing — with **no error**.
The loss simply never moves. The parameter count is the only honest detector.

---

### ⭐⭐ 2.2 — Partial retraining, end to end

**Task.** Build a frozen-backbone classifier for hymenoptera by hand — no `TransferLearningRun`.
Five steps: load → freeze → replace head → optimizer over trainable only → train 6 epochs.
Report best val accuracy and the train/val gap.

**Predict first.** Will the train/val gap be large or small? Justify from the parameter count.

**Hint.** `[p for p in model.parameters() if p.requires_grad]` when building the optimizer.

**What you should observe.** A small gap. With ~1,000 trainable parameters there is little
capacity to memorise 244 images — **freezing is itself a strong regulariser.**

---

### ⭐⭐ 2.3 — The BatchNorm trap

**Task.** Run the same frozen-backbone configuration twice on EuroSAT with `batch_size=16`,
once with `freeze_bn_stats=True` and once `False`. Compare accuracy **and** trainable parameter
counts.

**Predict first.** Will the trainable parameter counts differ? Will the accuracies?

**Hint.** `RunConfig(..., freeze_bn_stats=False)`. Small batches make BN statistics noisy,
which is when this bug bites hardest.

**What you should observe.** **Identical** parameter counts, **different** accuracy — and adapting
statistics will probably *win*, which is not what most people expect. BatchNorm running statistics
are *buffers*, not parameters: `requires_grad` does not touch them, and in train mode they update
on every forward pass. So a "frozen" backbone quietly recalibrates to your domain.

**Then repeat it on hymenoptera** and compare the size of the effect. The gain is much larger on
the far domain, where your data's statistics differ most from ImageNet's. The lesson is not
"always freeze BN" — it is that this is a **decision you are making whether you know it or not**,
it makes your "frozen baseline" not actually frozen, and it makes your results depend on batch
size.

---

### ⭐⭐ 2.4 — Frozen backbone as a preprocessor

**Task.** Train a linear probe on cached features (`pipeline.linear_probe`) and compare against
the full frozen-backbone training loop from 2.2: accuracy and wall-clock time.

**Predict first.** How much faster? Will the accuracies match exactly?

**What you should observe.** Much faster, near-identical accuracy. A frozen backbone is a
*fixed preprocessing step* — the "deep learning" problem has collapsed into logistic regression
on 512 numbers. The caveat: cached features **cannot be augmented**, so on very small datasets
the probe may trail slightly.

---

### ⭐⭐⭐ 2.5 — Where does the frozen ceiling sit?

**Task.** Sweep training-set size (5, 10, 25, 50, 100, 200 images per class) on EuroSAT with a
frozen backbone. Plot accuracy against size on a log axis.

**Predict first.** Does the curve keep rising, or flatten? If it flattens, what is the limiting
factor — the amount of data, or the features?

**Hint.** `experiments.compare_data_sizes("eurosat", sizes=(...))`.

**What you should observe.** It flattens. Past the plateau, more data cannot help, because the
limit is that the frozen features do not *encode* what separates your classes. **A flattening
curve is your empirical signal to unfreeze.**

---

# Part 3 — Choosing the freeze line

### ⭐⭐ 3.1 — Sweep the freeze line

**Task.** On **both** datasets, run `head`, `layer4+`, `layer3+`, `all` with a backbone LR of
1e-4 and a head LR of 1e-3. Tabulate accuracy and trainable percentage.

**Predict first.** For each dataset, where does accuracy peak? Does it keep rising as you
unfreeze more?

**What you should observe.** The peak sits at a **different place for each dataset** — that
difference is the entire content of the decision matrix.

---

### ⭐⭐ 3.2 — Discriminative learning rates

**Task.** With everything unfrozen (`trainable="all"`), compare `backbone_lr=None` (i.e. the
same as the head) against `backbone_lr = head_lr / 100`. Everything else identical.

**Predict first.** How large will the difference be — a point or two, or more?

**Hint.** `freezing.describe_param_groups(freezing.param_groups(m, 1e-3, 1e-5))` to see the
groups before training.

**What you should observe.** On the near domain the gap is dramatic. **The single most
effective safeguard in the whole session is one keyword argument.**

---

### ⭐⭐⭐ 3.3 — Verify a freeze actually took effect

**Task.** Train with `trainable="layer4+"`, then measure `evaluate.weight_drift()` against a
pre-training snapshot. Confirm `stem`, `layer1`, `layer2`, `layer3` all read **exactly 0.0**.

**Predict first.** What would a non-zero value in a frozen group mean?

**Hint.** `snapshot = models.snapshot_backbone(model)` **before** training.

**What you should observe.** Exact zeros. Anything else means your freeze did not apply — for
example because you rebuilt the head after freezing, or re-ran a cell out of order.

---

### ⭐⭐⭐ 3.4 — Does it generalise beyond ResNet?

**Task.** Repeat the freeze-line sweep with `mobilenet_v3_small` (its groups are named
`block1`…`block4`). Does the best freeze line land in the same relative position?

**Hint.** `freezing.group_names(model, "mobilenet_v3_small")`.

**What you should observe.** The vocabulary changes, the principle does not: freeze the general
part, retrain the specific part.

---

# Part 4 — Full fine-tuning

### ⭐⭐ 4.1 — Reproduce catastrophic forgetting

**Task.** Fully unfreeze on hymenoptera and sweep the backbone LR over
`1e-2, 1e-3, 1e-4, 1e-5, 1e-6`. Record accuracy **and** feature drift for each.

**Predict first.** What happens at 1e-2? What does 1e-6 converge to, and why?

**Hint.** `experiments.compare_learning_rates("hymenoptera", backbone_lrs=(...))`.

**What you should observe.** At the largest LR the model is destroyed — at or below chance.
At the smallest it converges to the frozen baseline, because a backbone that barely moves *is*
frozen. Accuracy peaks where drift is **moderate**: enough adaptation, not enough destruction.

---

### ⭐⭐ 4.2 — Diagnose two bad runs

**Task.** Produce one **overfitting** failure and one **forgetting** failure deliberately. Run
`evaluate.diagnose()` on each and confirm it names the right one.

**Predict first.** What would you change to *cause* each failure? Which measurement
distinguishes them?

**Hint.** Forgetting: unfreeze everything at a high backbone LR. Overfitting: unfreeze
everything at a *low* LR, disable augmentation, and train many epochs on a tiny subset.

**What you should observe.** Both look like "disappointing accuracy". **Drift separates them,**
and they need opposite fixes — which is why diagnosing before changing anything matters.

---

### ⭐⭐⭐ 4.3 — Can ordering alone rescue a bad learning rate?

**Task.** Three runs, 10 epochs, schedule `{0: "head", 3: "layer4+", 6: "layer3+"}`:
1. all-at-once, backbone LR 1e-3
2. gradual, backbone LR 1e-3
3. gradual, backbone LR 1e-5

Report **final accuracy, best accuracy, and the epoch the best occurred** for each.

**Predict first.** The damage happens when the backbone first meets a random head's gradients.
So does *delaying* that exposure fix it, with no change to the learning rate?

**Hint.** `TransferLearningRun(cfg, unfreeze_schedule={...})`. Note that the optimizer must be
**rebuilt** whenever the trainable set changes — read `train.train_model` to see where, and why
`unfreezer.step()` returns a boolean.

**What you should observe — the answer is no.** Ordering alone barely helps. Look at *which epoch*
the gradual-naive run peaked on: **before its first unfreeze**, while still training the head
alone. At a 1e-3 backbone LR, unfreezing never helped at any point.

Print `val_loss` per epoch: it explodes by orders of magnitude after each unfreeze while *training*
accuracy keeps climbing. Only run 3 stays stable.

**The correction:** gradual unfreezing is a **complement to a correct learning rate, not a
substitute for one.** It controls *when* the backbone is exposed; the LR controls *how hard it is
hit*. Also notice all three peaked before their final epoch — that is `restore_best` justifying
itself.

---

### ⭐⭐⭐ 4.4 — Build the safeguard ablation

**Task.** Start from the worst configuration (unfrozen, naive LR) and add safeguards one at a
time, measuring after each: discriminative LR → warmup → layer-wise decay → early stopping.
Which single one recovers the most?

**Predict first.** Rank the four by expected impact before measuring.

**What you should observe.** They are not equal. Identify the one that does most of the work —
and note that it is also the cheapest to apply.

---

# Capstone — apply the framework to an unseen dataset

**Task.** Take `dataset="synthetic"` (or bring your own via `torchvision.datasets.ImageFolder`)
and **place it in the decision matrix from measurements alone**, without being told where it
belongs:

1. Extract frozen features; compute nearest-centroid accuracy and `lift_over_chance`.
   → near or far domain?
2. Record the frozen-backbone baseline.
3. Sweep dataset size. Has the frozen curve flattened?
4. Based on 1–3, **predict in writing** which quadrant you are in and which strategy should win.
5. Test your prediction: run `head`, `layer4+`, and `all` (with safe LRs).
6. Was your prediction right? If not, which measurement misled you?

**Deliverable.** Half a page: the four measurements, your predicted strategy, the measured
result, and — if they disagreed — your explanation of why.

**This is the actual skill.** Not "freeze the backbone", but *"here is how I determined what to
freeze for this dataset, and here is the evidence."*

---

## Self-check — can you answer these without notes?

1. Why is a fresh head's learning rate different from the backbone's?
2. You froze every parameter. Name a way the backbone can still change.
3. Your fine-tuned model scores below the frozen baseline. What do you measure next, and what
   do the two possible answers tell you to do?
4. Why does moving the freeze line from `head` to `layer4+` change the trainable percentage so
   dramatically in a ResNet-18?
5. Your frozen-backbone accuracy has plateaued as you add data. What does that mean, and what
   do you do?
6. Does freezing the backbone make inference faster? Why or why not?
7. What is the one number you must record before trying any fancier strategy?
