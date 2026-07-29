# Worked Solutions — Transfer Learning Exercises

Runnable solutions for `teaching/exercises.md`. **Try the exercise before reading the solution** —
and in particular, make your prediction first. Being wrong on a prediction is the mechanism by
which this material sticks.

> **On the numbers below.** Where a solution quotes a result, it is what this package produced on
> an Apple M-series GPU with seed 42 (see `data/results/`). On different hardware the third
> decimal may move. **The relationships are what matter and they are stable** — if your ordering
> differs from the ordering described here, that is worth investigating.

### Shared setup

```python
import torch, torch.nn as nn, torchvision
import transfer_learning as tl
from transfer_learning import config, data, models, freezing, features, train, evaluate
from transfer_learning import safeguards, experiments, viz, pipeline
from transfer_learning.config import RunConfig
from transfer_learning.pipeline import TransferLearningRun

tl.hello()
config.set_seed(42)
```

---

# Part 1 — Fundamentals

## ⭐ 1.1 — Read the anatomy of a pre-trained model

```python
model = models.build_model("resnet18", num_classes=2, pretrained=True)

print(freezing.describe_groups(model, "resnet18"))
print("\ntotal parameters:", f"{sum(p.numel() for p in model.parameters()):,}")
print("feature dimension:", models.feature_dim(model, "resnet18"))

layer4_params = sum(p.numel() for p in model.layer4.parameters())
total = sum(p.numel() for p in model.parameters())
print(f"layer4: {layer4_params:,} = {100*layer4_params/total:.1f}% of the network")
print(f"head:   {sum(p.numel() for p in model.fc.parameters()):,}")
```

**Answers.** Total 11,177,538 · `layer4` 8,393,728 (**75.1%**) · head 1,026 · feature dim 512.

**What you should observe.** Most people guess 20–30% for `layer4`. It is 75%. ResNets widen as
they deepen — each stage doubles the channel count, and parameter count in a conv layer scales
with `in_channels × out_channels`, so the last stage dominates quadratically.

**Why it matters.** Moving the freeze line from `head` to `layer4+` takes you from 0.01% to 75.1%
trainable in one step. There is no gentle intermediate unless you go finer-grained than whole
blocks.

---

## ⭐ 1.2 — The from-scratch control

```python
bundle = data.load_dataset("hymenoptera", image_size=160)

results = {}
for name, kwargs in [
    ("scratch", dict(pretrained=False, trainable="all", backbone_lr=1e-3)),
    ("frozen",  dict(pretrained=True,  trainable="head")),
]:
    cfg = RunConfig(name=name, dataset="hymenoptera", epochs=6, batch_size=32,
                    head_lr=1e-3, patience=None, image_size=160, **kwargs)
    results[name] = TransferLearningRun(cfg, bundle=bundle, verbose=False).execute()

for name, t in results.items():
    print(f"{name:<10} trainable={t.param_summary['trainable']:>12,} "
          f"({t.param_summary['trainable_pct']:>5.1f}%)  val_acc={t.val_acc:.4f}")
```

**Result.** scratch ≈ 0.66 · frozen ≈ 0.92 — the frozen backbone wins by roughly **25 points**
while training **0.009%** of the parameters.

**Why.** With 244 images, 11.2M randomly initialised parameters have no chance of discovering
edge detectors, texture detectors and part detectors from scratch. The pre-trained model does not
need to discover them — it already has them, and only has to learn a 512→2 linear map.

**The habit.** Never report a transfer-learning number without this control. "We got 92%" is
uninterpretable; "we got 92% versus 66% from scratch" is evidence that the pre-training did the
work.

---

## ⭐⭐ 1.3 — How much does the backbone already know?

```python
readiness = experiments.compare_domains(("hymenoptera", "eurosat"), train_subset=200)
```

Or by hand, to see the mechanism:

```python
bundle = data.load_dataset("hymenoptera", augment=False)
loader, _ = data.get_dataloaders(bundle, batch_size=64, shuffle_train=False)
model = models.build_model("resnet18", bundle.num_classes, pretrained=True)

feats, labels = features.extract_features(model, loader, "resnet18")
sep = features.feature_separability(feats, labels)
print(sep)
```

**Result.** hymenoptera: centroid ≈ 0.96 against a chance of 0.50 → lift ≈ 0.93.
EuroSAT: centroid ≈ 0.81 against a chance of 0.10 → lift ≈ 0.79.

**The subtlety this exercise is really about.** You cannot compare 0.96 with 0.81 directly. With
2 classes you get 0.50 for free; with 10 you get 0.10. `lift_over_chance` normalises this: *of the
distance between guessing and perfect, how much do the frozen features already cover?*

**A caution about `between_within_ratio`:** it is **not** comparable across datasets with
different class counts, because the mean inter-centroid distance is averaged over a different
number of pairs. Use it to compare backbones on the *same* dataset. This is documented in
`features.feature_separability` — it was found by running the comparison and noticing the number
disagreed with every other measurement.

---

# Part 2 — Partial retraining

## ⭐ 2.1 — Find the silent freeze bug

**`b` is broken.** It replaces the head *first*, so the subsequent
`for p in m.parameters(): p.requires_grad = False` sweeps up the new head along with everything
else. Nothing is trainable.

```python
def build_a():
    m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.DEFAULT)
    for p in m.parameters():
        p.requires_grad = False
    m.fc = nn.Linear(m.fc.in_features, 2)     # new layer → requires_grad=True by default
    return m

def build_b():
    m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.DEFAULT)
    m.fc = nn.Linear(m.fc.in_features, 2)
    for p in m.parameters():
        p.requires_grad = False               # freezes the head too
    return m

for label, fn in [("A", build_a), ("B", build_b)]:
    print(label, models.trainable_summary(fn()))
```

**What you would see if you trained `b`.** No exception. Six epochs of output. A loss that moves
in the 4th decimal (only because BatchNorm running statistics still shift) and validation accuracy
pinned near chance. Every symptom points at "the model can't learn this", and none at "the
optimizer has no parameters".

**How PyTorch lets this happen.** `optimizer.step()` over an empty-of-trainable parameter list is
a no-op, not an error. Some optimizers warn on a genuinely empty list, but here the list is not
empty — it contains 11.2M parameters, all with `requires_grad=False`.

**The detector.** `models.trainable_summary(m)` → `trainable=0`. Print it every time.

---

## ⭐⭐ 2.2 — Partial retraining, end to end

```python
bundle = data.load_dataset("hymenoptera", image_size=160)
train_loader, val_loader = data.get_dataloaders(bundle, batch_size=32, seed=42)

config.set_seed(42)
model = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.DEFAULT)
for p in model.parameters():
    p.requires_grad = False
model.fc = nn.Linear(model.fc.in_features, bundle.num_classes)
model.to(config.get_device())

freezing.freeze_batchnorm(model)                        # decide about BN explicitly
models.print_trainable_summary(model, "frozen")         # VERIFY

trainable = [p for p in model.parameters() if p.requires_grad]
optimizer = torch.optim.AdamW(trainable, lr=1e-3, weight_decay=1e-4)
criterion = nn.CrossEntropyLoss()

for epoch in range(6):
    model.train()
    freezing.freeze_batchnorm(model)                    # .train() undid it — reapply
    tr_loss, tr_acc, _ = train.run_epoch(model, train_loader, criterion, optimizer)
    va_loss, va_acc = train.evaluate_model(model, val_loader, criterion)
    print(f"epoch {epoch+1}: train_acc={tr_acc:.3f} val_acc={va_acc:.3f} gap={tr_acc-va_acc:+.3f}")
```

**Prediction answer: the gap is small** (typically under 0.05). Overfitting requires capacity, and
1,026 parameters cannot memorise 244 images.

**The underrated point.** Freezing is not only a way to save compute — it is a **structural
regulariser**. It constrains the hypothesis space to "linear functions of a fixed feature map",
which on small data is exactly the constraint you want. Compare the ≈0.13 gap of the naive
full fine-tune in `data/results/strategies_hymenoptera.json`.

**Note the two `freeze_batchnorm` calls.** The first sets it up; the second is required because
`model.train()` walks the module tree and puts every BN layer back into training mode. Miss the
second and the freeze silently lapses after epoch 1. `train.train_model()` handles this for you.

---

## ⭐⭐ 2.3 — The BatchNorm trap

```python
traces = []
for label, freeze_bn in [("BN frozen", True), ("BN adapting", False)]:
    cfg = RunConfig(name=label, dataset="eurosat", epochs=6, batch_size=16,
                    trainable="head", head_lr=1e-3, freeze_bn_stats=freeze_bn,
                    patience=None, image_size=112, train_subset=100, val_subset=100)
    traces.append(TransferLearningRun(cfg, verbose=False).execute())

for t in traces:
    print(f"{t.config['name']:<14} trainable={t.param_summary['trainable']:>6,} "
          f"val_acc={t.val_acc:.4f}  feature_drift={t.feature_drift['cosine_distance']:.3f}")
```

**Prediction answers.** Parameter counts are **identical**. Accuracies are **different** — and on
EuroSAT, substantially so.

**The result probably contradicts your expectation.** Letting BN statistics adapt **helps** — on
EuroSAT by a wide margin (≈ +17 points in this package's runs), and on hymenoptera by a smaller
but real amount (≈ +2 points). It is free domain adaptation: the running statistics recalibrate
to your data's brightness and contrast distribution, at the cost of zero trainable parameters and
no gradient. The far domain gains more because its statistics differ from ImageNet's the most.

**So what is the actual lesson?** Emphatically not "always freeze BN" — and note that freezing is
not the automatically-safe choice either. The lesson is that BN statistics are a **decision you
are making whether you know it or not**:

- Your parameter count says the backbone is frozen. It is not.
- Your "frozen baseline" is not a clean baseline, so every comparison against it is confounded.
- Your results shift when you change batch size, because small batches give noisy statistics.

Make it explicit (`freeze_bn_stats=...`), record it, and — if you leave it adapting — say so when
you report the number.

**When freezing genuinely is the right call:** when you need a *clean* frozen baseline for a
comparison, and when your batches are small or unrepresentative, because BN estimates its
statistics per batch and noisy estimates are what turn this from a free win into instability.

**Measuring it directly:**

```python
snapshot = models.snapshot_backbone(model)   # before training
# ... train ...
print("weights moved:", evaluate.weight_drift(model, snapshot))     # ~0.0 when frozen
print("BN stats moved:", evaluate.bn_stat_drift(model, snapshot))   # NOT 0.0
```

Two separate functions on purpose: weights move because of gradients, buffers move because of
forward passes. Keeping them apart is what lets you attribute a change to the right mechanism.

---

## ⭐⭐ 2.4 — Frozen backbone as a preprocessor

```python
import time

probe = pipeline.linear_probe("hymenoptera", epochs=60, verbose=False)

cfg = RunConfig(name="frozen-full-loop", dataset="hymenoptera", trainable="head",
                epochs=6, batch_size=32, head_lr=1e-3, patience=None,
                image_size=160, augment=False)
full = TransferLearningRun(cfg, verbose=False).execute()

print(f"linear probe   : {probe['val_acc']:.4f} in {probe['elapsed']:.1f}s")
print(f"full loop      : {full.val_acc:.4f} in {full.wall_time:.1f}s")
```

**Why it is so much faster.** The backbone is frozen, so its output for a given image is identical
in epoch 1 and epoch 60. The full loop recomputes 11.2M parameters' worth of forward pass every
epoch to produce a vector it already computed. The probe computes it **once**.

**Why the accuracies are close but not identical.** Two reasons, both worth knowing:
1. **No augmentation in the probe.** Cached features freeze one arbitrary crop per image. This is
   the real trade-off — on very small datasets, augmentation is doing useful work and the probe
   gives it up. (`extract_features` warns if you hand it an augmented loader.)
2. Different optimisation path: the probe does full-batch gradient descent on cached vectors, the
   loop does mini-batch SGD.

**The conceptual payoff.** With a frozen backbone you are not doing deep learning. You are doing
**logistic regression on 512 numbers**, with a fixed and rather good feature extractor. That
reframing tells you what question to ask: *is a linear boundary in this feature space good enough
for my task?* If yes, freeze. If no, no amount of head training will save you — you need to
change the space, which means unfreezing.

---

## ⭐⭐⭐ 2.5 — Where does the frozen ceiling sit?

```python
rows = experiments.compare_data_sizes("eurosat", sizes=(5, 10, 25, 50, 100, 200))
fig = viz.plot_data_size_curve(rows, "EuroSAT — frozen backbone vs dataset size")
```

**What you should observe.** A steep initial climb, then a clear flattening.

**Reading it correctly.** Early on, you are **data-limited**: the linear head has too few examples
to estimate 512 weights per class reliably, and every extra image helps. After the knee, you are
**representation-limited**: the head can already be fitted well, and the remaining errors are
cases the frozen features simply do not distinguish. Adding a thousand more images cannot inject
information that the feature extractor discards.

**Why this is the most useful exercise for real work.** It converts "should I fine-tune?" from a
matter of taste into an observation. If the curve is still climbing, get more data — it is cheaper
and safer than unfreezing. If it has flattened and you still need accuracy, unfreezing is the only
remaining lever.

---

# Part 3 — Choosing the freeze line

## ⭐⭐ 3.1 — Sweep the freeze line

```python
for ds, kwargs in [("hymenoptera", dict(image_size=160, batch_size=32)),
                   ("eurosat", dict(image_size=112, batch_size=64,
                                    train_subset=200, val_subset=100))]:
    bundle = data.load_dataset(ds, **{k: v for k, v in kwargs.items()
                                      if k in ("image_size", "train_subset", "val_subset")})
    print(f"\n=== {ds} ===")
    for spec in ["head", "layer4+", "layer3+", "all"]:
        cfg = RunConfig(name=spec, dataset=ds, trainable=spec, epochs=6,
                        head_lr=1e-3, backbone_lr=1e-4, patience=None, **kwargs)
        t = TransferLearningRun(cfg, bundle=bundle, verbose=False).execute()
        print(f"  {spec:<9} val_acc={t.val_acc:.4f}  trainable={t.param_summary['trainable_pct']:>5.1f}%"
              f"  drift={t.feature_drift['cosine_distance']:.3f}")
```

**What you should observe.** The peak sits in a **different place for each dataset** — shallower
(more unfreezing) for EuroSAT, and at or near `head`/`layer4+` for hymenoptera.

**The point.** Accuracy does **not** rise monotonically with unfreezing. There is an optimum, and
its location is a property of your data, not of the architecture. That is why the decision matrix
has four cells rather than one rule.

---

## ⭐⭐ 3.2 — Discriminative learning rates

```python
bundle = data.load_dataset("hymenoptera", image_size=160)
for name, blr in [("same LR as head", 1e-3), ("head / 100", 1e-5)]:
    cfg = RunConfig(name=name, dataset="hymenoptera", trainable="all", epochs=6,
                    head_lr=1e-3, backbone_lr=blr, patience=None, image_size=160)
    t = TransferLearningRun(cfg, bundle=bundle, verbose=False).execute()
    print(f"{name:<18} val_acc={t.val_acc:.4f}  drift={t.feature_drift['cosine_distance']:.3f}")
```

Inspect the groups before training:

```python
m = models.build_model("resnet18", 2, pretrained=True, seed=42)
freezing.set_trainable(m, "all")
print(freezing.describe_param_groups(freezing.param_groups(m, head_lr=1e-3, backbone_lr=1e-5)))
```

**Result.** The gap on the near domain is large — roughly ten points in this package's runs.

**Why.** At step 0 the head is random, so the loss is maximal and the gradient is large. But that
gradient is large **because of the head**, not because the backbone is wrong. Applying it to the
backbone at full magnitude moves excellent weights a long way in a direction that encodes nothing
about your task. Discriminative LRs simply decline to do that.

**Layer-wise decay** goes further, scaling the LR down with depth into the past:

```python
freezing.param_groups(m, head_lr=1e-3, backbone_lr=1e-5, layer_decay=0.75)
# stem ≈ 3.2e-06, layer1 ≈ 4.2e-06, layer2 ≈ 5.6e-06, layer3 ≈ 7.5e-06, layer4 = 1e-05, head = 1e-03
```

The `stem` ends up learning ~300× slower than the head. That is the hierarchy from Notebook 02
encoded directly into the optimizer.

---

## ⭐⭐⭐ 3.3 — Verify a freeze actually took effect

```python
bundle = data.load_dataset("hymenoptera", image_size=160)
train_loader, val_loader = data.get_dataloaders(bundle, 32)

config.set_seed(42)
model = models.build_model("resnet18", 2, pretrained=True, seed=42)
snapshot = models.snapshot_backbone(model)          # BEFORE any training

freezing.set_trainable(model, "layer4+")
cfg = RunConfig(epochs=2, trainable="layer4+", head_lr=1e-3, backbone_lr=1e-3, patience=None)
train.train_model(model, train_loader, val_loader, cfg, verbose=False)

for group, value in evaluate.weight_drift(model, snapshot).items():
    print(f"  {group:<8}{value:>10.6f}")
```

**Expected output.** `stem`, `layer1`, `layer2`, `layer3` all **exactly `0.000000`**; only
`layer4` non-zero.

**What a non-zero value in a frozen group means.** Your freeze did not apply to what you think it
did. Common causes: you rebuilt the head or a module *after* freezing; you re-ran cells out of
order; you passed all parameters to the optimizer and weight decay shrank the frozen ones; or you
froze a *copy* of the module rather than the one in the model.

**Why parameters only, not `state_dict()`.** An earlier version of this function walked the full
state dict, which includes BatchNorm's `running_mean` and `running_var`. Those are buffers that
move on forward passes with no gradient — so a genuinely frozen group could show non-zero "weight
drift" and the check became meaningless. `weight_drift` covers parameters; `bn_stat_drift` covers
buffers. Two mechanisms, two measurements.

---

## ⭐⭐⭐ 3.4 — Does it generalise beyond ResNet?

```python
m = models.build_model("mobilenet_v3_small", num_classes=2, pretrained=True)
print(freezing.group_names(m, "mobilenet_v3_small"))
# ['stem', 'block1', 'block2', 'block3', 'block4', 'head']

for spec in ["head", "block4+", "block3+", "all"]:
    mm = models.build_model("mobilenet_v3_small", 2, pretrained=True, seed=42)
    groups = freezing.set_trainable(mm, spec, arch="mobilenet_v3_small")
    print(f"{spec:<9} {groups} → {models.trainable_summary(mm).trainable_pct:.1f}%")
```

**What you should observe.** The group names change; the principle does not. Freeze the general
part, retrain the specific part.

**One architectural difference worth noting.** MobileNetV3's parameters are distributed more
evenly than a ResNet's, so `block4+` is around 80% rather than ResNet's 75% concentrated in a
single stage — and its head is a `Sequential` containing dropout, so head replacement must swap
only the final `Linear` (see `models._replace_head`). Replacing the whole `Sequential` would
silently discard regularisation the architecture was designed with.

---

# Part 4 — Full fine-tuning

## ⭐⭐ 4.1 — Reproduce catastrophic forgetting

```python
traces = experiments.compare_learning_rates(
    "hymenoptera", backbone_lrs=(1e-2, 1e-3, 1e-4, 1e-5, 1e-6), verbose=False)

frozen = experiments.load_traces("strategies_hymenoptera")
frozen_acc = next(t.val_acc for t in frozen if t.config["name"] == "frozen (head)")
print(experiments.comparison_table(traces))
fig = viz.plot_lr_sweep(traces, baseline=frozen_acc)
```

**Prediction answers.**
- **At 1e-2:** the model lands at roughly chance (~0.49 on a binary problem). Not "poor" —
  **destroyed.** Worse than the untrained backbone it started from.
- **At 1e-6:** it converges to the frozen baseline. A backbone that barely moves *is* a frozen
  backbone. This is a useful sanity check that the sweep is behaving.
- **Optimum:** around 1e-4, a factor of 10 below the head.
- **Drift:** decreases as LR decreases, and accuracy peaks where drift is **moderate**.

**The shape of the story.** Too little drift → you have not adapted anything, so you have merely
paid for a frozen model. Too much → you have overwritten features that took 1.28M images to learn.
The peak is where adaptation happens without destruction.

**A detail worth noticing.** At the very smallest learning rates, weight drift is essentially zero
but **feature drift is not**. That is BatchNorm again: `trainable="all"` means nothing is frozen,
so the running statistics adapt on every forward pass regardless of the learning rate. It is the
same mechanism as exercise 2.3, showing up in a completely different experiment.

---

## ⭐⭐ 4.2 — Diagnose two bad runs

```python
bundle_near = data.load_dataset("hymenoptera", image_size=160)

# FORGETTING: unfrozen backbone at the head's learning rate
forget = TransferLearningRun(RunConfig(
    name="forgetting", dataset="hymenoptera", trainable="all", epochs=6,
    head_lr=1e-3, backbone_lr=1e-3, patience=None, image_size=160,
), bundle=bundle_near, verbose=False).execute()

# OVERFITTING: unfrozen at a SAFE lr, no augmentation, tiny subset, many epochs
overfit = TransferLearningRun(RunConfig(
    name="overfitting", dataset="hymenoptera", trainable="all", epochs=20,
    head_lr=1e-3, backbone_lr=1e-5, augment=False, train_subset=15,
    patience=None, image_size=160,
), verbose=False).execute()

frozen_acc = next(t.val_acc for t in experiments.load_traces("strategies_hymenoptera")
                  if t.config["name"] == "frozen (head)")

for t in (forget, overfit):
    h = train.History(**{k: v for k, v in t.history.items()
                         if k in train.History.__dataclass_fields__})
    print(f"\n===== {t.config['name']} =====")
    print(evaluate.diagnose(h, baseline_acc=frozen_acc, drift=t.feature_drift))
```

**What distinguishes them.**

| | Overfitting | Catastrophic forgetting |
|---|---|---|
| val vs frozen baseline | can be at or above | **below** |
| train/val gap | **large** | can be small |
| feature drift | **low** | **high** |
| fix | freeze more, augment, early stop | backbone LR ÷100, warmup, gradual unfreeze |

**Why this matters more than it sounds.** The common real-world failure is applying the
overfitting fix to a forgetting problem — adding dropout and augmentation to a model whose actual
issue is a 1e-3 learning rate on pre-trained weights. Nothing improves, and several hours
disappear, because the treatment was for a different disease.

**Caveat on `diagnose()`.** It is a heuristic over thresholds, not an oracle. Its value is that it
gives you a *procedure* for a disappointing result — instead of the usual response, which is to
change three things at once and re-run.

---

## ⭐⭐⭐ 4.3 — Can ordering alone rescue a bad learning rate?

```python
schedule = {0: "head", 3: "layer4+", 6: "layer3+"}
arms = [
    ("all-at-once (naive LR)",      None,     "all",      1e-3),
    ("gradual (naive LR)",          schedule, "layer3+",  1e-3),
    ("gradual + discriminative LR", schedule, "layer3+",  1e-5),
]

traces = []
for name, sched, trainable, blr in arms:
    cfg = RunConfig(name=name, dataset="hymenoptera", epochs=10, batch_size=32,
                    trainable=trainable, head_lr=1e-3, backbone_lr=blr,
                    patience=None, image_size=160)
    traces.append(TransferLearningRun(cfg, unfreeze_schedule=sched, verbose=False).execute())

print(f"{'run':<32}{'final':>9}{'best':>9}{'best ep':>9}{'drift':>9}")
for t in traces:
    print(f"{t.config['name']:<32}{t.val_acc:>9.4f}{t.history['best_val_acc']:>9.4f}"
          f"{t.history['best_epoch']+1:>9}{t.feature_drift['cosine_distance']:>9.3f}")

# The decisive detail — what each unfreeze EVENT does:
for t in traces:
    if t.config["name"].startswith("gradual"):
        print(f"\n{t.config['name']}")
        h = t.history
        for i, (va, vl, tr) in enumerate(zip(h["val_acc"], h["val_loss"], h["trainable_at_epoch"])):
            mark = "  <-- UNFROZE" if i and tr != h["trainable_at_epoch"][i-1] else ""
            print(f"  ep{i+1:>3}  val_acc={va:.4f}  val_loss={vl:>9.4f}  {'+'.join(tr)}{mark}")
```

**Prediction answer: no.** This exercise exists to kill a plausible intuition.

**The decisive evidence.** The gradual-naive run's **best epoch is before its first unfreeze** —
while it was still training the head alone. Every unfreeze event after that made it worse. At a
1e-3 backbone LR, unfreezing never helped at any point in the run.

**The mechanism, visible in `val_loss`.** After each unfreeze it explodes by orders of magnitude
(in this package's runs, from ~0.31 to ~76) while *training* accuracy keeps climbing toward 0.97.
That divergence is the backbone being rewritten into something that fits the training set and
generalises worse. Ordering did not prevent the damage — it **rescheduled** it, into two smaller
events instead of one big one.

**What actually works** is the third arm: the same schedule with the backbone LR 100× lower. It is
stable throughout, and its feature drift is ~0.005 — the backbone was essentially *preserved*
while the head did the work.

> **Gradual unfreezing is a complement to a correct learning rate, not a substitute for one.**
> It controls *when* the backbone is exposed; the learning rate controls *how hard it is hit*
> when that happens. Get the second one wrong and the first only postpones the damage.

This is consistent with 4.4: **discriminative learning rates do the overwhelming majority of the
work**, and the ordering safeguards are refinements on top of a correct LR, not replacements for one.

**The implementation trap this exercise is really teaching.** An optimizer captures its parameter
list **at construction time**. When `GradualUnfreezer` flips `requires_grad` to `True` on `layer4`,
those parameters are not in the existing optimizer and will never be updated — `requires_grad=True`
notwithstanding. That is why `unfreezer.step()` returns a boolean and why `train.train_model`
rebuilds the optimizer when it returns `True`. Read that branch; it is four lines, and it is the
difference between the schedule working and silently doing nothing.

**A bonus finding.** All three runs peaked well before their final epoch. Whatever else you
conclude, use `patience` with `restore_best=True` — the good model existed in every run here, and
two of the three threw it away.

---

## ⭐⭐⭐ 4.4 — Build the safeguard ablation

```python
bundle = data.load_dataset("hymenoptera", image_size=160)
base = dict(dataset="hymenoptera", trainable="all", epochs=6, batch_size=32,
            head_lr=1e-3, patience=None, image_size=160)

ladder = [
    ("0. naive (nothing)",        dict(backbone_lr=1e-3)),
    ("1. + discriminative LR",    dict(backbone_lr=1e-5)),
    ("2. + warmup",               dict(backbone_lr=1e-5, warmup_epochs=1)),
    ("3. + layer-wise decay",     dict(backbone_lr=1e-5, warmup_epochs=1,
                                       extra={"layer_decay": 0.75})),
    ("4. + early stop/restore",   dict(backbone_lr=1e-5, warmup_epochs=1,
                                       extra={"layer_decay": 0.75}, patience=2,
                                       restore_best=True)),
]

prev = None
for name, over in ladder:
    cfg = RunConfig(name=name, **{**base, **over})
    t = TransferLearningRun(cfg, bundle=bundle, verbose=False).execute()
    delta = "" if prev is None else f"  ({t.val_acc - prev:+.4f})"
    print(f"{name:<26} val_acc={t.val_acc:.4f}  drift={t.feature_drift['cosine_distance']:.3f}{delta}")
    prev = t.val_acc
```

**Expected ranking.** **Discriminative learning rates do the overwhelming majority of the work.**
The remaining safeguards contribute smaller, sometimes noise-sized increments on a run this short.

**The honest conclusion — and it is the useful one.** If you take exactly one thing from Block 3,
take this: **give the backbone a much smaller learning rate than the head.** It is one keyword
argument, and it prevents the failure mode that the other five safeguards are mostly mitigating
around the edges.

Warmup and gradual unfreezing become more valuable in the settings where the first few steps are
riskiest: larger models, larger batch sizes, higher head LRs, and longer schedules. Early
stopping matters most when you train long enough to overfit — with 6 epochs on a frozen-ish model
you often never get there.

**A methodological caveat to state out loud.** With single runs and no seed averaging, differences
under ~1–2 points on a 153-image validation set are within noise. Do not over-read a +0.007. If
you want to rank the small effects honestly, run each configuration across several seeds and
compare distributions — which is itself the lesson about how to evaluate any training change.

---

# Capstone — apply the framework to an unseen dataset

```python
DATASET = "synthetic"      # or your own via torchvision.datasets.ImageFolder

# --- 1. Place it: near or far? -------------------------------------------
bundle = data.load_dataset(DATASET, augment=False)
loader, _ = data.get_dataloaders(bundle, 64, shuffle_train=False)
model = models.build_model("resnet18", bundle.num_classes, pretrained=True)
feats, labels = features.extract_features(model, loader, "resnet18")
sep = features.feature_separability(feats, labels)
print("centroid acc:", round(sep["nearest_centroid_acc"], 4),
      "| chance:", round(sep["chance"], 3),
      "| lift:", round(sep["lift_over_chance"], 3))

# --- 2. The frozen baseline — RECORD THIS --------------------------------
probe = pipeline.linear_probe(DATASET, epochs=60, verbose=False)
print("frozen baseline:", round(probe["val_acc"], 4))

# --- 3. Has the frozen curve flattened? ----------------------------------
rows = experiments.compare_data_sizes(DATASET, sizes=(10, 25, 50, 100), verbose=True)

# --- 4. PREDICT IN WRITING, before step 5 --------------------------------
#     Quadrant: ______   Expected winner: ______   Why: ______

# --- 5. Test the prediction ----------------------------------------------
for spec, blr in [("head", None), ("layer4+", 1e-4), ("all", 1e-5)]:
    cfg = RunConfig(name=spec, dataset=DATASET, trainable=spec, epochs=6,
                    head_lr=1e-3, backbone_lr=blr, patience=None)
    t = TransferLearningRun(cfg, verbose=False).execute()
    print(f"{spec:<9} val_acc={t.val_acc:.4f}  drift={t.feature_drift['cosine_distance']:.3f}")
```

**What a good deliverable looks like.** Not "I got 94%". Something like:

> *Frozen features gave a nearest-centroid accuracy of 0.62 against a chance of 0.25 — lift 0.49,
> so a moderately far domain. The frozen baseline was 0.71 and the size sweep had clearly
> flattened by 50 images/class, so more data would not have helped. I predicted `layer4+` would
> win, since the domain is far but the dataset is small. Measured: `head` 0.71, `layer4+` 0.86,
> `all` 0.83. The prediction held, and `all` losing to `layer4+` is consistent with the dataset
> being too small to support full fine-tuning.*

**That paragraph is the skill.** Not the freezing recipe — the ability to justify a choice from
measurements and to notice when the measurements disagree with you.

---

## Self-check answers

1. **Why different learning rates?** The head is randomly initialised and knows nothing, so it
   needs to move fast. The backbone is already excellent, so every step is a step away from a good
   solution unless the gradient is genuinely informative. A single LR serves neither.

2. **How can a frozen backbone still change?** BatchNorm running statistics are buffers, not
   parameters. `requires_grad` does not apply to them, and they update on every forward pass in
   train mode.

3. **Below the frozen baseline — what next?** Measure feature drift. High drift → catastrophic
   forgetting (cut the backbone LR, add warmup, unfreeze gradually). Low drift → an optimisation
   problem (check the head LR, epochs, and whether the head was actually reinitialised).

4. **Why is `head` → `layer4+` such a jump?** ResNet-18 keeps ~75% of its parameters in `layer4`,
   because channel counts double with depth and conv parameter counts scale with
   `in_channels × out_channels`.

5. **Frozen accuracy plateaued as data grows?** You are representation-limited, not data-limited.
   The features do not encode what separates your classes. More data cannot help; unfreezing can.

6. **Does freezing speed up inference?** No. It changes *training* cost only — the same layers run
   in the same way at serving time. For inference cost, use a smaller architecture.

7. **The one number to record first?** The frozen-backbone baseline. Without it, no later result
   is interpretable.
