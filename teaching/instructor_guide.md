# Instructor Guide — Transfer Learning (C7-W1-S2)

**Format:** 120-minute live session
**Modality:** Live coding + discussion. Six Colab-compatible notebooks driven from a shared
`transfer_learning` package.
**Pedagogy:** Every block runs **WHY → WHAT → HOW**. WHY always includes the recurring question
**"What happens if you get this decision wrong?"**
**Central thesis (say it three times — open, after the collapse demo, and close):**
*Pre-trained weights are a fragile asset you are borrowing. What you freeze, how fast you learn,
and when you stop either preserve them or destroy them.*

> **How to use this guide.** Section 3 (the minute-by-minute run sheet) is the spine. Sections
> 1–2 are pre-flight. Sections 4–6 are the facilitation playbook, Q&A bank, and timing
> contingencies you dip into live. Every block gives you: the WHY hook, the "what if you get this
> wrong?" question, WHAT talking points, the HOW (notebook + cells), predict-before-run
> checkpoints, and discussion questions with model answers.

> **All numbers in this guide are measured**, recorded on mps (Apple Silicon GPU) with torch
> 2.13.0, seed 42. Regenerate: `python scripts/run_benchmarks.py`. If you re-run on
> different hardware the third decimal may move; the *relationships* are what you teach, and
> those are stable.

---

## 1. Session overview, objectives, and pre-req check

### 1.1 One-paragraph overview

Learners arrive knowing *that* pre-trained models exist and can be reused. This session makes
them fluent in transfer learning as a **sequence of engineering decisions** — what to freeze, how
fast to learn, when to stop — each with a named, demonstrable failure mode. The through-line is
causal: **an unfrozen backbone at a head-sized learning rate destroys the very asset you came
for.** We build partial retraining by hand (so there is no magic), trigger catastrophic
forgetting deliberately, then remove it one safeguard at a time. The session ends with a decision
matrix every cell of which was filled in by a measurement made during the class.

### 1.2 Learning objectives

By the end, a learner can:
1. **Explain** why pre-trained features transfer, and which parts of a network transfer best.
2. **Identify** which parts of a model are typically frozen or retrained, and justify the choice
   from dataset size and domain similarity.
3. **Perform partial retraining** from a pre-trained model, and **verify** the freeze took effect.
4. **Recognise** when full fine-tuning is appropriate — from measurements, not intuition.
5. **Modify a training configuration to fine-tune safely**: discriminative LRs, warmup, gradual
   unfreezing, early stopping.
6. **Diagnose a disappointing run** and distinguish overfitting from catastrophic forgetting.

### 1.3 Pre-req check (2-min opener — do this live)

Thumbs up/down; you are calibrating, not gatekeeping:
- "You've trained a CNN in PyTorch — `model.train()`, a loss, an optimizer." (Y/N)
- "You know what a pre-trained model is." (Y/N)
- "You've used `torchvision.models` or `ImageFolder`." (Y/N)
- "You're comfortable with `requires_grad`." (Y/N)

**If several are shaky on `requires_grad`:** good — that is Notebook 03's core content and it is
built up from scratch. **If several have never trained a CNN:** reassure them; every training
loop is provided and they will be reading and modifying, not writing from zero.

---

## 2. Materials checklist & setup

### 2.1 What you need open
- [ ] All six notebooks pre-loaded (Colab tabs or JupyterLab): `01_…` … `06_…`
- [ ] `slides/transfer_learning.html` projected (press **S** for speaker notes)
- [ ] `data/results/` present — the recorded benchmarks the notebooks read from
- [ ] This guide + `teaching/learner_handout.md`
- [ ] **A pre-run copy of the catastrophic-forgetting output**, in case a live run behaves

### 2.2 ⚠️ Run this the day before AND in the room

```bash
python scripts/prefetch_data.py --features
```

Downloads both datasets (~140 MB), the ImageNet weights (~45 MB), and builds the feature caches.
**Thirty learners simultaneously pulling this over venue wifi will cost you the first fifteen
minutes of a two-hour session.** If the network fails entirely, every notebook accepts
`dataset="synthetic"`, which needs no network at all.

### 2.3 The compute story

Everything is CPU-first: cached frozen features, 160px/112px inputs, capped subsets. Auto-detects
CUDA → MPS → CPU. Full timings for the guided block are in §5. **Nobody is blocked by not having
a GPU.**

### 2.4 Known environment gotcha

If `import torchvision` fails with `No module named '_lzma'`, that Python was built without the
xz library (common with pyenv on macOS). Fix: `brew install xz` and rebuild, or use Homebrew's
`python3`. Worth mentioning pre-emptively if learners are on their own machines — it is confusing
and has nothing to do with torch.

---

## 3. Minute-by-minute run sheet (120 minutes)

### 3.0 The diagram — draw it once, return to it at every block

```
                    ┌─────────────────────────────┐
   input image ───▶ │  stem    ❄️  edges, colour   │  most general
                    │  layer1  ❄️  textures        │
                    │  layer2  ❄️  texture combos  │
                    │  layer3  ❄️  object parts    │
                    │  layer4  ❄️  class-specific  │  most ImageNet-specific
                    ├─────────────────────────────┤
                    │  head    🔥  YOUR classes    │  always random, always trained
                    └─────────────────────────────┘
```

**Recurring line:** *"The freeze line is the only decision that makes this transfer learning.
Everything else is ordinary training."*

### 3.1 Master timing table

| Time | Min | Block | Mode | Notebook |
|---|---|---|---|---|
| 0:00–0:15 | 15 | Why transfer learning | Conceptual | 01 |
| 0:15–0:30 | 15 | What pre-trained models know | Concept + demo | 02 |
| 0:30–1:00 | 30 | **Partial retraining** | **Guided practice** | 03 |
| 1:00–1:30 | 30 | **Choosing what to freeze** | **Guided practice** | 04 |
| 1:30–1:50 | 20 | Full fine-tuning | Demonstration | 05 |
| 1:50–2:00 | 10 | Decision framework + debugging | Demonstration | 06 |

Maps exactly to the agenda's 30 conceptual / 60 guided practice / 30 demonstration.

---

### Block 1 · 0:00–0:15 — Why transfer learning *(Notebook 01)*

**WHY hook (2 min).** "You have 244 photos of ants and bees. ResNet-18 has 11.2 million
parameters. Fitting 11.2M parameters to 244 images is not a hard problem — it's an *ill-posed*
one."

**Ask the room:** *"Who has trained a CNN from scratch on a few hundred images? What happened?"*
You will hear "it overfit immediately." That is your setup.

**WHAT (5 min).** The anatomy: backbone (reusable) + head (never reusable). Draw the diagram.
The key reframe: those 11.2M parameters are not *about* ImageNet classes — they encode edges,
textures, parts. Somebody already paid the 1.28M-image bill.

**⏸ PREDICT-BEFORE-RUN (3 min) — do not skip.**
Two ResNet-18s, same data, same epochs, same LR. A: from scratch, 11,177,538 trainable.
B: frozen backbone, 1,026 trainable. **Make them commit out loud.** Ask for a show of hands on
"who thinks from-scratch wins?" — usually a third of the room.

**HOW (3 min).** Run the recorded-results cell.

| | trainable | val acc |
|---|---|---|
| from scratch | 11,177,538 (100%) | **0.6601** |
| frozen backbone | 1,026 (0.009%) | **0.9150** |

**Land it slowly:** *"The model allowed to change almost nothing beat the model allowed to change
everything — by 25 points. Not because it had more
capacity. It had less. Because it started from a better place."*

**What if you get this wrong?** The instinct "more trainable parameters = better model" leads
people to default to full fine-tuning. On small data that instinct costs accuracy.

**Close (2 min).** The `layer4` = 75% of parameters table. Preview the decision matrix.

**Discussion Q:** *"Why is the head never reusable, even between two 10-class problems?"*
→ *Model answer:* the head's output units are bound to a specific ordered class list. Unit 7 means
"golden retriever" only because of how it was trained. Two different 10-class problems have no
correspondence between their unit 7s. Also the input side is fine — it's the *semantics of the
outputs* that don't transfer.

---

### Block 2 · 0:15–0:30 — What pre-trained models know *(Notebook 02)*

**WHY hook (1 min).** *"'Freeze the backbone' is advice about an object you have never inspected.
Let's look inside it."*

**HOW — conv1 filters (4 min).** Run the filter grid. Point at the oriented edges and
colour-opponent blobs. **The line:** *"Learned from ImageNet, but nothing about them is about
ImageNet. An edge is an edge in a satellite image, an X-ray, or a photo of an ant. This is the
part you should essentially never retrain — nothing task-specific to improve, plenty to break."*

**Optional 20-second aside** (good for the keen ones): these look almost exactly like Gabor
filters, described in mammalian visual cortex decades before AlexNet. Every network trained on
natural images rediscovers them.

**⏸ PREDICT (2 min).** Nearest-centroid accuracy, **no training at all**, on both datasets.
Chance is 50% and 10% respectively. Which dataset's features are closer to solved?

**HOW — the measurement (4 min).**

| dataset | domain | chance | centroid acc | lift |
|---|---|---|---|---|
| hymenoptera | near | 0.50 | 0.9631 | **0.926** |
| EuroSAT | far | 0.10 | 0.8110 | **0.790** |

**Emphasise the chance-normalisation.** Comparing raw accuracies across datasets with different
class counts is a classic error and worth calling out explicitly.

**HOW — the PCA plots (3 min).** Two classes largely separated; ten classes visibly entangled.
**The bridge to the rest of the session:** *"A linear head draws a straight boundary in this
space. On the left that's nearly enough. On the right it isn't — and to fix that you have to
change the space itself. Which means unfreezing."*

**Close (1 min).** The hierarchy table: general → specific with depth.

**Discussion Q:** *"EuroSAT images are 64×64; the backbone was trained at 224×224. Is that a
domain shift?"* → *Model answer:* yes, and an under-appreciated one. Domain shift is not only
about content — resolution, sensor, framing and colour statistics all count. EuroSAT has content
shift *and* resolution shift stacked.

---

### Block 3 · 0:30–1:00 — Partial retraining *(Notebook 03)* 🔨 HANDS ON

> **Laptops open from here.** This and Block 4 are the 60-minute guided-practice segment.

**WHY (2 min).** Keep every learned feature; learn only how to combine them. It *cannot* destroy
the backbone — no gradient reaches it. And it gives you **the baseline number any fancier approach
must beat.** Instil that as a professional habit.

**HOW — the five steps (8 min).** Walk them through: load → freeze → replace head → optimizer over
trainable only → verify. Type it live; let them type along.

**⚠️ The ordering bug (6 min) — the highlight of this block.**
Show both orderings. **Act it out:** *"Ordering B produces no error. It trains for however many
epochs you asked. The loss never moves. You get a model at chance accuracy and nothing anywhere
tells you why."*

Then: *"This is not contrived. It's exactly what you get when you freeze in one cell and re-run
an earlier cell that rebuilds the head — which in notebooks happens constantly."*

**The habit to instil:** print `trainable_summary()` after every freezing decision.
`requires_grad = False` never raises; the parameter count is the only honest detector.

**⚠️ The BatchNorm decision (6 min).**
Ask: *"You froze every parameter. Is the backbone frozen?"* Let them answer yes. Then reveal:
running statistics are **buffers**, not parameters, and they update on every forward pass.

**Then show the measurement — and note it probably contradicts what they expect:**

| dataset | BN frozen | BN adapting | Δ |
|---|---|---|---|
| hymenoptera (near) | 0.9020 | 0.9216 | +2.0 pts |
| EuroSAT (far) | 0.6760 | 0.8490 | **+17.3 pts** |

**Do not teach "always freeze BN".** Adapting the statistics helped on **both** datasets here —
modestly on the near domain, substantially on the far one. It is *free domain adaptation*: no
trainable parameters, no gradient.

The honest lesson is about **visibility, not correctness**: same parameter count, different
model, a "frozen baseline" that is not actually frozen, and results that move with batch size.
It is a **decision to make explicitly and record**, not a precaution to apply blindly.

*(If a learner asks "so should I just always leave them adapting?" — the answer is: measure it,
and be aware that with small or unrepresentative batches the statistics get noisy, which is
exactly when it can hurt.)*

**⏸ PREDICT (2 min).** Epoch time? Will train accuracy hit 100%? Will the train/val gap be large
or small?

**HOW — train it (4 min).** Run 6 epochs. ≈1s/epoch on a GPU, a few times that on CPU.

**Observe:** small train/val gap (~+0.032).
**Say it:** *"With ~1,000 trainable parameters there is very little capacity to memorise 244
images. Freezing is itself a powerful regulariser — an underrated reason to prefer it on small
data."*

**HOW — the fast path (2 min).** Linear probe on cached features. **The reframe:** *"With a frozen
backbone, 'deep learning' has collapsed into logistic regression on 512 numbers."*
Mention the honest trade-off: cached features cannot be augmented.

**🔨 Exercise 3.1 (rest of block).** Same recipe on EuroSAT. Circulate.

**Discussion Q:** *"Why does the frozen model overfit so much less?"* → *Model answer:* overfitting
needs capacity. 1,026 parameters cannot memorise 244 images. Freezing is a constraint on the
hypothesis space — the same reason regularisation works, applied structurally.

---

### Block 4 · 1:00–1:30 — Choosing what to freeze *(Notebook 04)* 🔨 HANDS ON

**WHY (2 min).** *"If 'always freeze the backbone' were right, this block wouldn't exist."*

**WHAT — the dial (5 min).** The freezing grammar table. **Emphasise the non-linearity:**
head → layer4+ jumps from 0.01% to 75.1%, because ResNet-18 keeps three quarters of its
parameters in its final block. Run the freeze diagrams.

**⏸ PREDICT (3 min) — the centrepiece of the session.**
Five strategies × two datasets. Have them fill in a 3-row grid:
- Which strategy wins on each dataset?
- Does `frozen` beat `scratch` on each?
- Does `full (naive LR)` beat `frozen` on each?

**The third row is the trap.** Make everyone commit.

**HOW — the flip (8 min).**

| strategy | hymenoptera (near) | EuroSAT (far) |
|---|---|---|
| from scratch | 0.6601 | 0.7190 |
| frozen (head) | **0.9150** | 0.6940 ← *worst* |
| partial (layer4+) | **0.9477** ← *best* | 0.8400 |
| full (naive LR) | 0.8366 ← *below frozen* | 0.8830 |
| full (safe LR) | 0.9346 | **0.9180** ← *best* |

**Walk the columns one at a time.** Points to land:
- Near: frozen (0.915) **beats** naive-full (0.837).
- Far: frozen (0.694) is **beaten by scratch** (0.719).
  ImageNet features are genuinely a poor fit for overhead imagery.
- **The lesson is not "freeze" or "fine-tune".** The same naive setting is catastrophic in one
  regime and nearly optimal in the other. *That* is why you need a procedure, not a rule.

**HOW — drift is neutral (4 min).** Show the comparison figure; put accuracy next to drift.
Near domain: highest drift = least accurate. Far domain: high drift = high accuracy.
**The line:** *"The question is never 'did the backbone change?' It's 'did the features NEED to
change?'"*

**WHAT — discriminative LRs (4 min).** Print the three param-group tables (naive / discriminative
/ layer-wise decay). The asymmetry: random head needs a large LR, excellent backbone needs a tiny
one.

**HOW — the data-size axis (3 min).** The EuroSAT sweep flattens.
**The takeaway to give them:** *"A flattening frozen-accuracy curve is your empirical signal to
unfreeze. Not a hunch — a plateau you can point at."*

**🔨 Exercise 4.1 (rest of block).** Sweep the freeze line on EuroSAT themselves.

**Discussion Q:** *"Why might unfreezing the `stem` be actively harmful?"* → *Model answer:* the
stem holds the most general features — edge and colour detectors that are correct for essentially
any natural image. There is nothing task-specific there to improve, so any update is drift away
from a good solution. This is exactly what layer-wise LR decay encodes.

---

### Block 5 · 1:30–1:50 — Full fine-tuning *(Notebook 05)* 👁 DEMO

**WHY — the four criteria (3 min).** Far domain, enough data, baselines plateaued, compute
available. *All four*, not any one.

**WHAT — the mechanism (4 min).** Walk the six-step forgetting sequence slowly.
**The crux is step 3:** the gradient is large because the **head** is random, but it lands on the
**backbone**. That asymmetry is the entire justification for discriminative learning rates.

**⏸ PREDICT (2 min).** LR sweep, everything unfrozen. What happens at 1e-2? What does 1e-6
converge to, and why?

**HOW — the sweep (5 min).** Frozen baseline: 0.9150. Chance: 0.50.

| backbone LR | val acc |
|---|---|
| `1e-2` | **0.4902** ← at chance. Destroyed. |
| `1e-3` | 0.8366 ← the naive default, **below** frozen |
| `1e-4` | **0.9412** ← optimum |
| `1e-5` | 0.9346 |
| `1e-6` | 0.9150 ← converges to the frozen baseline |

**Say the thesis a second time here.**

**HOW — diagnosis (3 min).** The overfitting-vs-forgetting table. **The practical failure:**
applying the overfitting fix (dropout, augmentation) to a forgetting problem whose real cause is
a 1e-3 backbone LR. Nothing improves, because you treated a different disease.

**HOW — gradual unfreezing (3 min). This one kills a plausible intuition — let it land.**

Set it up as a question: *"the damage is about timing, so can we fix it with timing alone?"*

| schedule | backbone LR | final | best | best epoch |
|---|---|---|---|---|
| all-at-once | 1e-3 | 0.6275 | 0.8366 | 6 |
| gradual | 1e-3 | 0.6863 | 0.8824 | **3** |
| gradual + discriminative LR | 1e-5 | **0.8366** | **0.8889** | 4 |

**The answer is no.** Point at the gradual-naive run's best epoch —
**3, before its first unfreeze.** At a 1e-3 backbone
LR, unfreezing never helped at any point in that run.

**Show the val_loss column in the notebook.** It explodes by orders of magnitude after each
unfreeze while *training* accuracy keeps climbing. That divergence is forgetting, visible live.

**Then the third row:** same schedule, backbone LR 100× lower → stable, feature drift
0.005 (backbone essentially
preserved). **The line:** *"Gradual unfreezing is a complement to a correct learning rate, not a
substitute. It controls WHEN the backbone is exposed; the LR controls HOW HARD it is hit."*

**Free bonus:** all three peaked before their final epoch — the `restore_best` argument in one
table. Mention the optimizer-rebuild gotcha.

**Close (2 min).** The safeguards checklist. Note explicitly that BN-stat freezing is **not** on
it — it's a decision, not a safeguard.

**Discussion Q:** *"We used AdamW throughout. Would SGD change the story?"* → *Model answer:* the
mechanism is identical — the failure is about step size relative to a good solution, not about
the optimizer. Adam's per-parameter scaling can make it somewhat *worse* by amplifying steps for
rarely-updated parameters. The safeguards apply either way.

---

### Block 6 · 1:50–2:00 — Decision framework + debugging *(Notebook 06)* 👁 DEMO

**The matrix (3 min).** Show it with the measured numbers in the cells. **This is the slide they
photograph — give them time.**

**The three cheap measurements (2 min).** Centroid accuracy → near/far. Size sweep → plateaued?
Frozen baseline → *record it*. Emphasise the third as the professional habit.

**The debug workflow (3 min).** Run `evaluate.diagnose()` on the deliberately-broken 1e-2 run,
then on the healthy 1e-4 run. **The habit:** do not change three things and re-run. Work the tree.

**Close (2 min).** Say the thesis a **third** time. Then the three measured facts:
1. 1,026 parameters beat 11.2M by 25 points.
2. The same naive LR: catastrophic on one dataset, nearly optimal on the other.
3. Both failure modes look identical from accuracy alone — drift separates them.

Point at `teaching/exercises.md` (capstone) and `teaching/learner_handout.md`.

---

## 4. Facilitation playbook

### 4.1 The three "act it out" moments
1. **The ordering bug** (Block 3). Type it wrong on purpose. Let the silence sit while the loss
   doesn't move.
2. **The verdict flip** (Block 4). Reveal the two columns one at a time, after they've committed.
3. **The 1e-2 collapse** (Block 5). "This is a binary problem. Chance is 50%. We got
   0.490."

### 4.2 Predict-before-run is not optional
Four checkpoints: Blocks 1, 2, 4, 5. Being wrong is where the learning happens. If the room won't
commit, call on people by name — a wrong prediction stated aloud is worth ten correct slides.

### 4.3 Misconceptions to pre-empt
| Misconception | Correction |
|---|---|
| "More trainable params = better" | Block 1's measured result. |
| "Freezing makes inference faster" | It changes *training* cost only. Same layers run at serving time. |
| "Always freeze BatchNorm" | Measured: adapting helped on *both* domains. It's a decision, not a precaution. |
| "High feature drift is bad" | Neutral. Failure on a near domain, success on a far one. |
| "Fine-tuning is strictly better, just slower" | Naive full fine-tuning lands **below** the frozen baseline on the near domain. |
| "Transfer learning always helps" | On EuroSAT the frozen backbone is beaten by training from scratch. |

### 4.4 If a live run misbehaves
Every notebook reads **recorded** results from `data/results/`, so the teaching numbers never
depend on a live run. If you're demoing live and it diverges, that's a teaching moment — show the
recorded trace and discuss what differed (device, seed, torch version).

---

## 5. Timing contingencies

| Situation | Cut this | Keep this at all costs |
|---|---|---|
| **10 min behind** | NB02 PCA plots; NB05 EuroSAT LR sweep | The verdict-flip table (Block 4) |
| **20 min behind** | Also NB04 data-size sweep; NB05 gradual unfreezing | Ordering bug; 1e-2 collapse; the matrix |
| **Ahead of schedule** | — | NB04 Exercise 4.1 live; mobilenet freeze groups; the capstone brief |
| **Room has no GPUs** | Nothing — CPU-first by design | Use `linear_probe` wherever the backbone is frozen |
| **Network is down** | — | `dataset="synthetic"` everywhere; recorded results still display |

**The irreducible core**, if you have only 45 minutes: Block 1's predict + result, Block 3's
ordering bug, Block 4's verdict-flip table, Block 5's 1e-2 collapse, Block 6's matrix.

---

## 6. Q&A bank

**"Which layers should I freeze for *my* dataset?"**
Don't answer with a rule. Answer with the procedure: measure centroid accuracy on frozen features
(near/far), sweep dataset size (plateaued?), record the frozen baseline. Then start at `layer4+`
with a backbone LR 10–100× below the head, and escalate only if measurement justifies it.

**"How many epochs should I train the head?"**
Until validation stops improving — which with a frozen backbone is usually few, because you're
fitting ~1,000 parameters. Use early stopping with `restore_best=True` and stop guessing.

**"Should I use a bigger backbone?"**
Only after you've established that the *current* backbone's features are the limit — i.e. the
frozen curve has plateaued and unfreezing has been tried. A bigger backbone on a small dataset
usually buys overfitting, not accuracy.

**"Does this apply outside vision — to LLMs?"**
The structure transfers directly: freeze most of the network, train a small task-specific part,
use a much lower LR on pre-trained weights, watch for catastrophic forgetting. LoRA and adapters
are the same idea with a different mechanism for "which parameters are trainable". The vocabulary
you learned today is the vocabulary of that literature.

**"Why AdamW and not SGD?"**
Convergence in few epochs, which is what a live session needs. SGD with momentum is often the
stronger choice for long fine-tuning runs; `RunConfig(optimizer="sgd")` switches it.

**"My frozen baseline is already 99%. What now?"**
Nothing — you're done. Ship it. This is a genuinely good outcome and people talk themselves out
of it because fine-tuning sounds more sophisticated.

**"Is 6 epochs enough to conclude anything?"**
Fair challenge, and worth conceding openly: it is enough to demonstrate the *relationships*
(which is what we're teaching), not to establish state-of-the-art numbers. Every comparison holds
epochs, seed and data fixed, so the differences are attributable. Longer runs move the absolute
numbers and preserve the ordering — encourage them to verify that themselves with
`RunConfig(epochs=20)`.

**"Why does `full (safe LR)` still lose to `partial` on the near domain?"**
Because on 244 images even a well-regularised full fine-tune has far more capacity than the data
supports. Partial retraining sits at a better point on the capacity/data trade-off. This is the
decision matrix's top-left cell, empirically.

---

## 7. What to leave them with

- `notebooks/` — the session, rerunnable
- `teaching/learner_handout.md` — every measured number, the cheat sheet, the glossary
- `teaching/exercises.md` — graded practice (⭐/⭐⭐/⭐⭐⭐) plus the capstone
- `scripts/run_benchmarks.py` — regenerate every number in every document

**The capstone is the real assessment:** place an unseen dataset in the decision matrix from
measurements alone, predict which strategy will win, then test the prediction. That is the skill —
not "freeze the backbone", but *"here is how I determined what to freeze, and here is the
evidence."*
