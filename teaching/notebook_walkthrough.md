# Notebook Walkthrough — Instructor Notes

**Every cell of all six notebooks, explained: WHY it exists, WHAT idea it carries, HOW it works.**

Written for teaching an audience that is **not strong on AI/ML**. Every technical idea
here is paired with a plain-language analogy you can say out loud. Numbers quoted are
the real recorded values from `data/results/*.json` — if you re-run the benchmarks they
will match.

---

## How to use this document

For each cell you get:

| Field | What it gives you |
|---|---|
| **WHY** | Why this cell is in the story at all. If you cut it, what breaks. |
| **WHAT** | The concept in plain language, with an analogy. |
| **HOW** | What the code actually does, line by line where it matters. |
| **Say this** | Words you can use verbatim at the front of the room. |
| **Expect** | The output/numbers students will see. |
| **They will ask** | The question that actually comes up, and the answer. |

---

## ⚠️ Errata — read before you teach Notebook 05

While preparing these notes I cross-checked every claim against the recorded data.
**Three statements in Notebook 05 do not match the measurements.** The most serious one
will make you teach the opposite of what the notebook proves.

### 1. Notebook 05, Recap point 4 — **wrong, and it contradicts the notebook's own body**

> Recap says: *"Gradual unfreezing rescues even a naive learning rate, because it protects the first few dozen steps."*

The body of the same notebook (cell 19) says the exact opposite, and the body is the one
the data supports:

| run | best val acc | at epoch | when it unfroze | final val loss |
|---|---|---|---|---|
| gradual (naive LR 1e-3) | 0.8824 | **epoch 3** | first unfreeze at epoch 4 | **76.21** |
| gradual + discriminative LR (1e-5) | 0.8889 | epoch 4 | first unfreeze at epoch 4 | 0.43 |

The naive-LR gradual run **peaked before it ever unfroze anything**. Every unfreeze event
after that made it worse, and validation loss exploded from 0.31 → 76.21. Ordering did
not rescue it; it only postponed the damage.

**What to teach:** gradual unfreezing is a **complement** to a correct learning rate, not
a substitute for one. (This also matches `teaching/exercises.md` 4.4, which finds that
discriminative learning rates do the overwhelming majority of the work.)

### 2. Notebook 05, cell 22 — *"even poor choices comfortably beat the frozen baseline"* (EuroSAT)

Not true at the extreme. On EuroSAT the frozen baseline is 0.6940, and a backbone LR of
`1e-2` gives **0.5650** — well below it. The claim holds for `1e-3` through `1e-6`, not
for `1e-2`. Say *"every reasonable choice"*, not *"even poor choices"*.

### 3. Notebook 05, cell 22 — *"the optimum sits at a higher learning rate than on the near domain"*

Both datasets peak at the **same** backbone LR, `1e-4` (near 0.9412, far 0.9530). What
actually differs is the **shape of the curve either side of the peak** — see the Notebook 05
cell 22 notes for the accurate version of this point.

Everything else I checked was accurate.

---
---

# The shared opening — cells 0 to 3 of *every* notebook

All six notebooks open with the same four cells. Explain them **once**, in Notebook 01,
then skip them for the rest of the day with "same four cells as before, run them."

---

### Cell 0 — MARKDOWN — the Colab badge

**WHY.** So a student with no Python installed can still take part. One click opens the
notebook in Google Colab with a free GPU.

**WHAT.** It is just an image that is also a hyperlink, pointing at this repo on GitHub.

**HOW.** The URL encodes `github/<user>/<repo>/blob/main/notebooks/<file>`. Colab reads
that, fetches the notebook from GitHub, and opens a live copy.

**Say this.** *"If anything on your laptop breaks today, click this badge and you are
running in Google's cloud in about fifteen seconds. Nobody should lose the session to a
broken install."*

**They will ask.** *"Will my changes be saved back to GitHub?"* No. Colab opens a
throwaway copy. Tell them to use File → Save a copy in Drive if they want to keep it.

---

### Cell 1 — MARKDOWN — the title block and the one takeaway

**WHY.** This is the thesis of the entire 120 minutes. It is repeated at the top of every
notebook on purpose — repetition is what makes it stick.

**WHAT.** The takeaway:

> *Pre-trained weights are a fragile asset you are borrowing. What you freeze, how fast
> you learn, and when you stop either preserve them or destroy them — downloading the
> model is the easy part.*

**Analogy — use this one all day, it carries the whole session.**
You have hired a **master chef** who trained for twenty years at a famous restaurant.
You want them to cook *your* menu.

- Their **cooking skills** — knife work, heat control, knowing when a sauce breaks — are
  what you are actually paying for. Those transfer to any kitchen. *(= the backbone)*
- Their **old restaurant's menu** is worthless to you. You are throwing it away. *(= the head)*
- The risk: if you shout corrections at them too aggressively on day one, they don't just
  learn your menu — they **forget how to cook**. *(= catastrophic forgetting)*

Downloading the model = hiring the chef. That's the easy part. Everything hard is what
you do in their first week.

**Say this.** *"Anyone can type `pretrained=True`. The entire skill of this field is
knowing what you are allowed to change afterwards, and how gently."*

---

### Cell 2 — MARKDOWN — the layer diagram

**WHY.** Students need one picture in their head for the whole session. This is it, and
it appears at the top of every notebook so it is never more than one scroll away.

**WHAT.** It shows a ResNet-18 split into six named blocks, stacked shallow → deep, with
a line drawn between "frozen" and "trainable".

```
   input image ───▶ │  stem    ❄️  edges, colour   │  ← most general
                    │  layer1  ❄️  textures        │
                    │  layer2  ❄️  texture combos  │
                    │  layer3  ❄️  object parts    │
                    │  layer4  ❄️  class-specific  │  ← most ImageNet-specific
                    ├─────────────────────────────┤
                    │  head    🔥  YOUR classes    │  ← always random, always trained
```

**Analogy — how a child learns to read.**
First you learn **letter shapes** (stem — edges and colours). Then you learn **letter
combinations**, `th`, `sh` (layer1 — textures). Then **words** (layer2). Then **phrases**
(layer3 — object parts). Then **the specific vocabulary of one subject**, like legal
jargon (layer4 — class-specific). And finally, **the exam you happen to be sitting**
(the head).

Letter shapes are useful whether you go on to read law, medicine or poetry. Legal jargon
is not. That is the whole hierarchy, and it is why the freeze line goes where it goes:
**you keep the general stuff and you retrain the specialised stuff.**

**Say this.** *"Everything we do today is choosing where to draw one horizontal line on
this picture. That is genuinely it. One line."*

**They will ask.** *"Who decided these five blocks?"* The ResNet authors. The names
`layer1`–`layer4` are literally the attribute names in the PyTorch model. We are not
inventing structure; we are reading it off the architecture.

---

### Cell 3 — CODE — the Colab bootstrap

**WHY.** So the identical notebook runs on a laptop and in Colab with zero edits. Without
this, half the room spends ten minutes on import errors.

**WHAT.** It answers three questions in order: *Am I in Colab? Are the libraries here?
Where is the project root?*

**HOW.** Walk the four moves:

```python
IN_COLAB = "google.colab" in sys.modules          # 1. detect environment
if IN_COLAB: _pip("torch", "torchvision", ...)     # 2. install if needed
try:    import transfer_learning                   # 3. is our package importable?
except ModuleNotFoundError:
    ...clone the repo (Colab) or add ".." to the path (local)...
if os.path.basename(os.getcwd()) == "notebooks":   # 4. stand in the project root
    os.chdir("..")
```

Point 4 matters more than it looks. Later cells open `data/results/....json` by relative
path. If the notebook is running inside `notebooks/`, those paths break. This cell steps
up one directory so every later path is written from the project root.

**Say this.** *"This cell is plumbing. It does nothing conceptual. Run it, wait for the
version line, and never think about it again."*

**Expect.**
```
transfer_learning v1.0.0  |  torch 2.13.0  |  device: mps (Apple Silicon GPU)
working dir: /.../transfer-learning
```
The `device` line will say `cuda` on Colab, `mps` on Apple Silicon, `cpu` otherwise.

**They will ask.** *"Do I need a GPU?"* No. Every heavy result today is pre-recorded in
JSON. The cells that train live use tiny images and small subsets and run in seconds on a
laptop CPU.

---
---

# Notebook 01 — Why transfer learning exists

**Duration:** 15 min · **Mode:** Conceptual · **Cells:** 15

### The story beat

The audience does not yet believe transfer learning is necessary. This notebook's job is
to **make them wrong out loud** — get them to write down a prediction, then show them a
model that trains 0.009% of its parameters beating one that trains 100%. Everything after
this notebook is easier to teach because they have been surprised once.

Do not skip the prediction. The surprise is the teaching device.

*(Cells 0–3 are the shared opening — see above.)*

---

### Cell 4 — MARKDOWN — WHY: the problem transfer learning solves

**WHY.** To establish stakes before showing any code. Students need to feel the problem
before they will care about the solution.

**WHAT.** You have 244 photos of ants and bees. A ResNet-18 has **11.7 million**
parameters. The notebook makes a precise point: fitting 11.7M parameters to 244 images is
not *hard*, it is **ill-posed**.

**Analogy — the exam with too few questions.**
Imagine an exam with 11.7 million blank spaces to fill in, and I give you only 244 clues.
There are astronomically many ways to fill the blanks that satisfy all 244 clues. Almost
all of them are nonsense that happens to fit. Only a vanishing few are "actually
understanding ants". With that few clues, you cannot tell them apart — so the model has
no reason to pick a good one. That is what *ill-posed* means: **not a hard problem, an
under-determined one.**

Contrast with *hard*: a hard problem has one right answer that takes effort to find. An
ill-posed problem has millions of answers that all look equally right on your data.

**HOW.** The table names the three costs of starting from random weights:

| Cost | The number |
|---|---|
| Data | ImageNet has 1.28M labelled images. You have 244. |
| Compute | Training ResNet-50 on ImageNet from scratch: days of GPU time. |
| Time | Weeks of experimentation to reach published accuracy. |

**Then the insight**, which is the actual content of the cell: most of those 11.7M
parameters are **not about ImageNet classes at all**. They are about edges, textures,
shapes and object parts — visual structure common to nearly all photographs. Somebody
already paid the 1.28M-image bill to learn them.

**Say this.** *"Transfer learning is not a clever trick. It is refusing to pay a bill
that somebody else has already paid."*

**They will ask.** *"Why not just collect more data?"* Sometimes you should. But for most
real problems — a rare defect on a production line, a rare disease on a scan — the data
does not exist to collect. Transfer learning is what makes those problems tractable at all.

---

### Cell 5 — MARKDOWN — ✋ Predict before you run

**WHY.** This is the single most important cell in the notebook and it contains no code.
A prediction that turns out wrong creates a memory. A fact read passively does not.

**WHAT.** Two ResNet-18s. **Identical** training images (244), epochs (6), learning rate.
One difference only:

- **Model A** — random weights, trains **everything**: 11,177,538 parameters.
- **Model B** — ImageNet weights, backbone frozen, fresh 2-class head: **1,026** parameters.

That is a **10,000× difference** in what is allowed to change.

**HOW to run it in the room.** Do not let them think it silently. Make it physical:

1. Ask everyone to write two numbers on paper.
2. Ask three people to say theirs out loud before you run anything.
3. *Then* run the cell.

**Say this.** *"Model A can change eleven million things. Model B can change one thousand.
Same photos, same time, same everything else. Write down the accuracy of each. I want a
number, not a feeling."*

**Expect them to say.** Most people put Model A ahead, or at least close. The instinct
"more trainable parameters = more powerful" is nearly universal and it is exactly the
instinct this session needs to break.

---

### Cell 6 — CODE — the measured result

**WHY.** To deliver the surprise with evidence, not assertion.

**WHAT.** Loads recorded benchmark results and prints two rows: the from-scratch model
and the frozen model.

**HOW.**
```python
with open("data/results/strategies_hymenoptera.json") as fh:
    bench = json.load(fh)
```
This is a **recorded** result, not a live training run. Two reasons, and say both out
loud because it teaches good practice:

1. **Speed** — the cell is instant, so the room doesn't sit watching a progress bar.
2. **Reproducibility** — the number on screen was produced by `scripts/run_benchmarks.py`
   and is regenerable with one command. Nothing in this course is a number somebody typed
   by hand into a slide.

The loop filters to just the two strategies being compared, and prints trainable
parameter count next to accuracy.

**Expect.**

| strategy | trainable params | val accuracy |
|---|---|---|
| scratch | 11,177,538 | **0.6601** |
| frozen (head) | 1,026 | **0.9150** |

**Say this.** *"The model that was allowed to change almost nothing beat the model that
was allowed to change everything — by twenty-five points. And it did it while training
nine-thousandths of one percent of itself."*

**They will ask.** *"Is that just because 6 epochs isn't enough for the scratch model?"*
Excellent question, and the honest answer is: more epochs would help it somewhat, but it
will never close the gap on 244 images — that is the ill-posedness from cell 4, and it is
not an epochs problem. Notebook 04's data-size sweep is the evidence.

---

### Cell 7 — MARKDOWN — what you should observe

**WHY.** To convert the surprise into a stated principle, and to name the cost of getting
it wrong. Every "what you should observe" cell in this course ends with *"what happens if
you get this wrong?"* — that framing is what makes it engineering rather than trivia.

**WHAT.** Frozen wins by ~25 points while training **0.009%** of the parameters. Not
because it had more capacity — it had **less**. Because it started from a better place.

**Analogy — the marathon.**
Two runners. Runner A starts at the start line and is allowed to sprint. Runner B starts
at mile 25 and is only allowed to walk. B wins. Not because B is faster — B is far
slower. **Starting position beat speed.** Pre-trained weights are the starting position.

**The failure this prevents.** *"If your instinct is 'more trainable parameters = better
model', you will reach for full fine-tuning by default, and on a small dataset that
instinct costs you accuracy."*

**Say this.** *"Capacity is only useful when you have the data to constrain it. Capacity
without data is just more ways to be wrong."*

---

### Cell 8 — MARKDOWN — WHAT: the anatomy of a pre-trained model

**WHY.** Before you can talk about freezing *part* of a model, students need to know the
model has parts.

**WHAT.** Every image classifier is exactly two things bolted together:

```
   image ──▶ [ BACKBONE ] ──▶ feature vector ──▶ [ HEAD ] ──▶ class scores
              conv layers        512 numbers       1 linear
```

- **Backbone** answers *"what visual structure is in this image?"* → **reusable**.
- **Head** answers *"which of MY classes is that?"* → **never reusable**, because it is
  hard-wired to ImageNet's 1000 classes.

**Analogy — the chef, continued.**
The backbone is the chef's **palate and technique**: they can taste a sauce and tell you
it needs acid. That judgement is useful in any restaurant. The head is their **old menu**:
"item 47 is the duck confit." Item 47 means nothing in your restaurant. You bin the menu
and keep the chef.

**Another analogy if they need it — the 512 numbers.**
The feature vector is like a **512-question survey** the backbone fills in about every
image: how much stripe-ness, how much fur-ness, how much metal-ness, how much round-ness.
It never says "ant". It says "here are 512 measurements". The head is then a very simple
rule on top: *"if measurement 88 is high and measurement 203 is low, call it a bee."*

**Say this.** *"Every recipe today starts with the same two moves: keep the backbone,
throw away the head. What differs between recipes is only how much of the backbone you
then allow to change."*

**They will ask.** *"Why exactly 512?"* It is a design choice of ResNet-18. ResNet-50
gives 2048. Nothing conceptual hangs on the number — it is just "how many measurements
this particular backbone reports."

---

### Cell 9 — CODE — look inside the backbone

**WHY.** To replace the phrase "the backbone" with a concrete, inspectable object. The
backbone is a **hierarchy, not a blob**, and students must see the parameter distribution
before cell 10's point lands.

**WHAT / HOW.**
```python
model = models.build_model("resnet18", num_classes=2, pretrained=True)
print(freezing.describe_groups(model, "resnet18"))
```

- `build_model(..., pretrained=True)` downloads ImageNet weights (cached after the first
  time) **and** swaps the 1000-class head for a fresh 2-class one. That head swap is
  automatic here; Notebook 03 does it by hand so students see it.
- `describe_groups` prints the six named groups with each group's parameter count.

**Say this.** *"We are not going to talk about 'the network' as one thing ever again.
It has named parts, and today we make decisions about them individually."*

---

### Cell 10 — MARKDOWN — the parameter imbalance

**WHY.** This is the cell that makes the freeze-line decision feel **consequential**
rather than cosmetic.

**WHAT.** `layer4` alone holds **8.4M of the 11.7M** parameters — **75% of the network
sits in its deepest, most ImageNet-specific block**. The head you actually need is **1,026**.

**Analogy — the iceberg / the office building.**
Picture a five-storey building where the top floor is bigger than the other four
combined. Deciding "should I renovate the top floor?" is not a small decision — it is
three-quarters of the building. Moving your freeze line down by one notch does not add
20% more trainable parameters. **It can add 75%.**

**Say this.** *"When somebody says 'I just unfroze the last block', they have not made a
small change. On ResNet-18 they have unfrozen three-quarters of the model."*

**They will ask.** *"Why is so much crammed into the last block?"* Because channel count
doubles and a convolution's parameter count grows with channels-in × channels-out. Layer4
runs 512 channels against 512, so each filter is enormous. It is an architectural fact,
not a decision anyone made about transfer learning — but it dominates transfer learning
anyway.

---

### Cell 11 — MARKDOWN — the spectrum of choices

**WHY.** To reframe transfer learning from "a technique" to "a dial", which is what makes
the rest of the session a series of decisions rather than a recipe.

**WHAT.**

| Strategy | What trains | Trainable | Use when |
|---|---|---|---|
| Feature extraction (frozen) | head only | ~0.01% | small data, near domain |
| Partial retraining | head + last block(s) | ~75% | medium data, or some domain shift |
| Full fine-tuning | everything | 100% | large data, far domain — **and only with safeguards** |
| *(From scratch)* | everything, random init | 100% | you have ImageNet-scale data |

**Analogy — the volume knob, not the on/off switch.**
People arrive thinking transfer learning is a switch: on or off, pretrained or not. It is
a **dial** with a continuum of settings, and today is about learning to turn it to the
right place for the data in front of you.

**Say this.** *"Read the right-hand column. Every row is correct — for a different
situation. Nobody in this room should leave with a single favourite setting."*

---

### Cell 12 — MARKDOWN — the decision matrix (empty)

**WHY.** To plant the framework early, deliberately **unfilled**. It gives the day a
visible destination: by Notebook 06 every box has a measured number in it.

**WHAT.** Two variables decide everything:

```
                        SMALL dataset                 LARGE dataset
 NEAR domain     │  Freeze backbone.          │  Fine-tune last block(s).  │
 (ImageNet-like) │  Train head only.          │  Discriminative LRs.       │
 FAR domain      │  Freeze early blocks,      │  Full fine-tune.           │
 (satellite,     │  train later blocks + head.│  Low LR + warmup +         │
  medical, …)    │  Augment hard.             │  layer-wise LR decay.      │
```

**Analogy — "domain" in one sentence.**
Domain distance = *"how much does my data look like the holiday photos on the internet?"*
Ants and bees are holiday photos. Satellite tiles shot straight down from orbit, or a
chest X-ray, are not.

**Say this.** *"Two questions: how much data, and how weird is it. That's the whole
framework. We are going to spend two hours earning the right to fill these four boxes
with measured numbers instead of opinions."*

**They will ask.** *"How near is near?"* You do not have to guess — Notebook 02 gives you
a 30-second measurement that answers it.

---

### Cell 13 — CODE — meet the two datasets

**WHY.** Because the whole session rests on comparing a near domain against a far one.
If students do not understand the two datasets, none of the flips later will land.

**WHAT / HOW.**
```python
print(data.describe_registry())
for key in ("hymenoptera", "eurosat"):
    spec = data.REGISTRY[key]
    print(f"── {spec.name} [{spec.domain} domain]")
    print(f"   {spec.teaching_note}\n")
```
`REGISTRY` is a dictionary of dataset specs — name, domain label, class count, and a
`teaching_note` written for exactly this moment.

**The two datasets, in plain terms:**

| | hymenoptera | EuroSAT |
|---|---|---|
| What it is | photos of ants and bees | satellite tiles of land cover |
| Classes | 2 | 10 |
| Train images | 244 | 2,000 (subset used here) |
| Chance accuracy | 50% | 10% |
| Domain | **near** | **far** |
| Why | ImageNet literally contains ant and bee classes | shot from orbit, 64×64 px, nothing like ImageNet |

**Say this.** *"These two are chosen to disagree. Almost every conclusion we reach today
is true for one of them and false for the other. If a rule survives both, it is a real
rule."*

---

### Cell 14 — MARKDOWN — recap

**WHY.** Consolidation. Also the bridge into Notebook 02.

**WHAT.** Four points:
1. Transfer learning exists because **features are more reusable than classifiers**.
2. A pre-trained model = **reusable backbone** + **disposable head**.
3. Frozen (1,026 params) beat scratch (11.2M) by ~25 points — *measured*.
4. The strategy is a **dial**, set by **dataset size** and **domain similarity**.

**Say this.** *"We asserted that the backbone's features are reusable. We have not
actually looked at them. That's the next fifteen minutes."*

---
---

# Notebook 02 — What a pre-trained model actually knows

**Duration:** 15 min · **Mode:** Concept + demo · **Cells:** 17

### The story beat

Notebook 01 made a **claim**: backbone features are reusable. This notebook **tests** it
two ways — by looking at the first layer with your own eyes, and by measuring how much of
the task the frozen features already solve **before any training**. It ends by explaining
*why* a linear head is sometimes not enough, which is the bridge to unfreezing.

*(Cells 0–3 are the shared opening.)*

---

### Cell 4 — MARKDOWN — WHY: you can't choose a freeze line blind

**WHY.** To justify the notebook's existence in one paragraph.

**WHAT.** *"Freeze the backbone" is advice about an object you have never inspected.*
The claim under test: **early layers learn general structure, deep layers learn
ImageNet-specific structure.**

That claim is load-bearing. If it is true, the freeze line has a **meaning** — it
separates reusable from task-specific. If it were false, freezing would be arbitrary
superstition.

**Say this.** *"We are about to check whether the advice everyone repeats is actually
true. If it isn't, we should stop repeating it."*

---

### Cell 5 — MARKDOWN — HOW: look at the first layer directly

**WHY.** Sets up the one genuinely visual moment of the session.

**WHAT.** The first convolution of a ResNet is **64 filters, each 7×7 pixels across 3
colour channels**. That is small enough to display as 64 tiny colour images. This is the
**one place in a deep network where the weights are directly interpretable** — everywhere
deeper, the weights operate on abstract features and look like noise to a human.

**Analogy.** It is the only window in an otherwise windowless building. Take the look.

---

### Cell 6 — CODE — draw the 64 filters

**WHY.** Seeing beats being told. This image is what students remember six months later.

**WHAT / HOW.**
```python
filters = model.conv1.weight.detach().cpu()          # [64, 3, 7, 7]

f = filters - filters.amin(dim=(1, 2, 3), keepdim=True)
f = f / f.amax(dim=(1, 2, 3), keepdim=True)
```

Explain the three moves:

1. **`model.conv1.weight`** — the raw learned numbers of the first layer. Shape
   `[64, 3, 7, 7]` = 64 filters × 3 colour channels × 7×7 pixels.
2. **`.detach()`** — "I am only looking, not training." It cuts the tensor loose from
   PyTorch's gradient bookkeeping. Without it you'd get an error trying to convert to
   numpy.
3. **The two normalisation lines** — raw filter weights are small numbers like `-0.02`
   to `0.05`, which display as uniform grey. Subtracting each filter's own minimum and
   dividing by its own maximum stretches it to fill the 0–1 range so the **structure**
   becomes visible. `keepdim=True` keeps the shape aligned for broadcasting.
   **Crucially this is done per filter** (`dim=(1,2,3)`), so a faint filter is stretched
   as much as a strong one — otherwise the bright ones would drown the rest.

Then a 4×16 grid of 64 subplots, `.permute(1, 2, 0)` to reorder PyTorch's
`(channels, height, width)` into matplotlib's `(height, width, channels)`.

**Expect.** A grid of 64 small tiles: **light-dark striped bars at many angles**, and
**coloured blobs** (red/green, blue/yellow).

**They will ask.** *"Why does it need normalising — is that cheating?"* No. We are not
changing the model, only the brightness of a picture of it, so a human eye can see the
pattern. Nothing downstream uses `f`.

---

### Cell 7 — MARKDOWN — what you should observe

**WHY.** To land the payoff and turn the picture into a rule.

**WHAT.** You see **oriented edge detectors** (bars at various angles) and
**colour-opponent blobs**. You see almost nothing that looks like "dog" or "car".

**This is the empirical basis for freezing.** These filters were learned *from* ImageNet
photographs, but nothing about them is *about* ImageNet.

**Say this — the line that lands.** *"An edge is an edge in a satellite image, in an
X-ray, and in a photo of an ant. This is the part of the network you should essentially
never retrain: there is nothing task-specific in it to improve, and plenty to break."*

**Analogy.** These are the network's **alphabet**. Every language uses letters. You would
not redesign the alphabet because you switched from writing recipes to writing contracts.

**The 20-second history note (worth telling — it makes the result feel inevitable).**
These look almost exactly like **Gabor filters**, which neuroscientists described in
mammalian visual cortex decades before AlexNet existed. Nobody programmed that in. Every
vision network trained on natural images **rediscovers them** from scratch. That is
strong evidence they are not an ImageNet artifact — they are what "looking at the
physical world" requires.

**They will ask.** *"So the network learned the same thing evolution did?"* Broadly, yes,
for this first layer — which is a good moment to say that the resemblance stops being so
clean deeper in.

---

### Cell 8 — MARKDOWN — HOW: measure what the deep features already do

**WHY.** Deep features cannot be drawn, so we need a different instrument. This cell
explains the instrument before using it.

**WHAT.** The procedure:
1. Run every image through the **frozen** backbone.
2. Collect its 512-number feature vector.
3. Compute the **average feature vector per class** (the "centroid").
4. Assign each image to the **nearest** centroid.
5. Count how often that is right.

**No training whatsoever happens.** No gradients, no epochs, no learning rate.

**Analogy — the map with two pins.**
Every image becomes a dot on a map. Put one pin at the **average ant** and one at the
**average bee**. Now classify a new photo purely by which pin it lands closer to. If that
works well, the map was already well organised **before you did anything** — and the
organiser was ImageNet.

**WHAT it tells you.** Nearest-centroid accuracy is a **lower bound** on what a trained
linear head could achieve. It measures how well-organised the frozen feature space
already is.

**Say this.** *"This is the cheapest useful measurement in deep learning. Thirty seconds,
no training, and it tells you which half of the decision matrix you're in."*

---

### Cell 9 — MARKDOWN — ✋ Predict before you run

**WHY.** Second forced prediction, and this one has a **trap** in it that teaches a real
skill.

**WHAT.** Predict nearest-centroid accuracy for:
- **hymenoptera** — 2 classes → **chance = 50%**
- **EuroSAT** — 10 classes → **chance = 10%**

**The trap, and it is the point of the cell:** *"which dataset's features are closer to
'already solved'? Careful — you cannot compare the raw percentages directly, because the
chance levels differ."*

**Analogy — the exam with different numbers of options.**
Scoring 80% on a **true/false** exam is unimpressive; random guessing gets 50%. Scoring
80% on a **ten-option multiple choice** exam is excellent; guessing gets 10%. Same
number, completely different achievement. **Always compare against chance, never in
absolute terms.**

**Say this.** *"I want two percentages, and then I want you to tell me which one is the
better result. Those are different questions and most people conflate them."*

---

### Cell 10 — CODE — measure both datasets

**WHY.** Delivers the measurement, and introduces the "lift" metric that fixes the
comparison problem.

**WHAT / HOW.**
```python
readiness = experiments.compare_domains(("hymenoptera", "eurosat"), train_subset=200)
```
One line, three things happening inside:
- **Feature extraction with caching** — the backbone runs **once** per dataset and the
  512-number vectors are saved. Re-running is instant. (Notebook 03 cell 17 explains why
  this is legitimate.)
- **Nearest-centroid baseline** — the no-training measurement from cell 8.
- **Linear probe** — actually train a small linear head on the cached features for 60
  epochs, to see what a trained head reaches.

**Expect (real recorded numbers):**

| dataset | domain | chance | centroid | probe | **lift** |
|---|---|---|---|---|---|
| hymenoptera | near | 0.500 | 0.963 | 0.935 | **0.926** |
| eurosat | far | 0.100 | 0.811 | 0.898 | **0.790** |

**How to read `lift`** — say this slowly, it is the key idea:

> *Of the distance between guessing and perfect, how much do the frozen features already
> cover with zero training?*

Worked example for hymenoptera: chance is 0.500, perfect is 1.000, so there is 0.500 of
distance to travel. Nearest centroid reaches 0.963, i.e. it travelled 0.463 of that 0.500
→ **0.926, about 93% of the way there, with no training at all.**

**They will ask.** *"Why is the probe (0.935) LOWER than the no-training centroid
(0.963) on hymenoptera?"* Great catch, and worth answering honestly: with only 244
training images and 60 epochs, the trained head starts to **overfit** — you can see it in
the printed trace, train accuracy hits 1.000 while val sits at 0.915. The centroid method
cannot overfit because it has nothing to fit. On a small enough dataset, the dumber
method can win. That is not a bug, it is a lesson.

---

### Cell 11 — MARKDOWN — what you should observe

**WHY.** Interprets the table and explains *why* EuroSAT is hard, which matters for every
later notebook.

**WHAT.** The near-domain dataset scores dramatically higher on **lift** (0.926 vs 0.790).
Two reasons, and the second one is usually missed:

1. **Content shift.** ImageNet literally **contains** ant and bee classes, so the backbone
   was explicitly trained to separate exactly these concepts. EuroSAT's overhead satellite
   tiles share almost nothing with ground-level photographs.
2. **Resolution shift.** EuroSAT tiles are **64×64**, far below the **224×224** the
   backbone expects. So there are **two** domain shifts stacked: content *and* resolution.

**Analogy — the chef again.**
Your master chef trained in French cuisine. Ask them to cook Italian: different, but the
knife work, the heat control, the palate all carry over. Now ask them to do **molecular
gastronomy in zero gravity**. Some fundamentals still apply, but much of what made them
excellent is now beside the point. EuroSAT is the zero-gravity kitchen.

**The failure this prevents.** *"If you assume a frozen backbone is 'good enough' without
measuring, you will accept a ceiling you did not know existed."*

**Say this.** *"Thirty seconds of measurement told us which half of the matrix each
dataset is in — before spending an hour training anything."*

---

### Cell 12 — MARKDOWN — HOW: see the feature space

**WHY.** Sets up the second visual, and pre-loads the crucial caveat: **no training has
happened**, so any structure is ImageNet's doing.

**WHAT.** Project the 512-dimensional frozen features down to 2D with **PCA** and colour
each point by its true class.

**Analogy — PCA in one sentence.**
You cannot photograph a 512-dimensional cloud. PCA is choosing the **camera angle that
shows the most spread** — the one flat picture that loses the least information. Like
photographing a flock of birds from the angle where they overlap least.

**Say this.** *"Remember: nothing has been trained. Every bit of structure you are about
to see was put there by ImageNet, for free, before we did anything."*

---

### Cell 13 — CODE — plot both feature spaces

**WHY.** Delivers the picture that makes "linear head" intuitive.

**WHAT / HOW.** Walk the loop once, since it does five things per dataset:

```python
bundle = data.load_dataset(ds_key, augment=False, train_subset=subset)
loader, _ = data.get_dataloaders(bundle, batch_size=64, shuffle_train=False)
model  = models.build_model("resnet18", bundle.num_classes, pretrained=True)
feats, labels = cache.get_or_extract(model, loader, dataset=ds_key, ...)
viz.plot_feature_space(features.pca_2d(feats), labels, bundle.classes, ...)
```

Two details worth pointing at:
- **`augment=False`** — augmentation randomly crops and flips. We want a clean, stable
  picture of the feature space, not a randomised one.
- **`shuffle_train=False`** — so features line up with their labels in a fixed order,
  making the cache reusable.
- **`cache.get_or_extract`** — runs the backbone only if these exact features aren't
  already saved on disk.

**Expect.** Two scatter plots. Left (hymenoptera): 2 colours, largely in separate regions.
Right (EuroSAT): 10 colours, visible structure but substantially more overlap.

---

### Cell 14 — MARKDOWN — what you should observe (**the bridge cell**)

**WHY.** This is the intellectual hinge of the entire session. Everything in Notebooks
04 and 05 exists because of the sentence in this cell.

**WHAT.**

> **A linear head is a straight boundary in this space.**

On the left, straight boundaries are nearly sufficient — which is *exactly* why a frozen
backbone plus one linear layer does well. On the right, several classes are entangled,
and **no straight line can pull them apart**.

> **To fix that you have to change the space itself — which means unfreezing.**

**Analogy — the library.**
The backbone arranged all the books on shelves. A linear head is a rule like *"everything
left of this aisle is fiction."* If the librarian already grouped fiction together, one
straight aisle works perfectly. If fiction and non-fiction are **interleaved on every
shelf**, no straight aisle will ever separate them — and you cannot fix that by choosing
a better aisle. **You have to re-shelve the library.** Re-shelving the library is what
unfreezing does.

**Say this, and pause after it.** *"That single sentence is why we spend the next sixty
minutes on the freeze line. If the space is good, don't touch it. If the space is wrong,
no amount of cleverness in the last layer will save you."*

---

### Cell 15 — MARKDOWN — WHAT: the hierarchy table

**WHY.** Converts everything observed into an actionable lookup table.

**WHAT.**

| Depth | Learns | Transfers to a new domain? | Freeze it? |
|---|---|---|---|
| `stem`, `layer1` | edges, colour, simple texture | **almost always** | yes, nearly always |
| `layer2` | texture combinations | usually | usually |
| `layer3` | object parts | if domains are related | **the interesting decision** |
| `layer4` | class-specific composition | only if domains are close | often retrain |
| `head` | your classes | never — it's random | **always train** |

**The rule the table encodes:** *freeze the part that generalises, retrain the part that
specialises. The further your domain is from ImageNet, the shallower the line has to move.*

**Say this.** *"Notice the third row is labelled 'the interesting decision'. Rows one, two
and five are basically automatic. The whole art is rows three and four."*

---

### Cell 16 — MARKDOWN — recap

**WHAT.** Four points:
1. `conv1` filters are **edge and colour detectors** — general-purpose, no reason to retrain.
2. Frozen deep features separate near-domain classes well, far-domain classes much less
   well — *measured*, no training.
3. A linear head draws **straight boundaries in a fixed space**. When that isn't enough,
   you must change the space.
4. The freeze line separates *general* from *specific*.

**Say this.** *"Enough looking. Next notebook you type the code."*

---
---

# Notebook 03 — Partial retraining: freeze the backbone, train the head

**Duration:** 30 min · **Mode:** 🔨 Guided practice — **they type this one** · **Cells:** 22

### The story beat

This is the **core skill** of the session and the longest hands-on block. By the end they
will have built a working transfer-learning classifier — and, more importantly, they will
have seen the **two ways to do it that fail silently**. Silent failures are the point.
A loud error teaches nothing; you just fix it. A silent one costs you a week.

Slow down here. Let them type. Do not paste ahead of them.

*(Cells 0–3 are the shared opening.)*

---

### Cell 4 — MARKDOWN — WHY: partial retraining is the right default

**WHY.** To justify starting at the conservative end of the dial.

**WHAT.** *"Keep every learned feature exactly as it is, and learn only how to combine
them into your classes."* For ResNet-18 on 2 classes that is **1,026 parameters out of
11,177,538 — 0.009%.**

Four reasons it is the sensible starting point:

- It **cannot** destroy the pre-trained features — they never receive a gradient.
- It needs very little data, because it is fitting very few parameters.
- It is fast: seconds, not minutes.
- It gives you the **baseline number** that any fancier approach has to beat.

**The professional habit — say this one twice.**
> *"Never report 'fine-tuning got 91%' without saying what freezing got, because you
> cannot otherwise know whether the fine-tuning helped at all."*

**Analogy — the chef's first week.**
You are not retraining the chef. You are handing them your menu and saying: *"cook this
with the skills you already have."* Zero risk to their skills, because you never touch
them. And whatever they produce in week one is the number every clever idea afterwards
must beat.

**Where 1,026 comes from** — students always want this: 512 inputs × 2 classes = 1,024
weights, plus 2 biases = **1,026**. Show the arithmetic; it demystifies the head entirely.

---

### Cell 5 — MARKDOWN — HOW: the five steps

**WHY.** Gives them the skeleton before any code, so each subsequent cell has a home.

**WHAT.**
```
1. Load the pre-trained model      (the borrowed asset)
2. Freeze the backbone             (protect it)
3. Replace the head                (it's the wrong shape AND the wrong classes)
4. Build an optimizer over ONLY the trainable parameters
5. Train — and verify the freeze actually took effect
```

**Note step 3's parenthesis** — the old head is wrong **twice over**: wrong *shape*
(1000 outputs, you need 2) and wrong *concepts* (it is tuned to ImageNet categories).
Even if your problem had exactly 1000 classes you would still throw it away.

**Say this.** *"We are writing this longhand instead of calling a helper function,
because the entire point of today is knowing what each step does. Helper functions come
later, once you'd be bored by them."*

**Flag step 5 now.** *"Step five is not optional, and it is the one everybody skips.
Steps two and three interact in a way that fails quietly."*

---

### Cell 6 — CODE — STEP 1: load the pre-trained model

**WHY.** Establishes the starting object and immediately surfaces the head mismatch.

**WHAT / HOW.**
```python
config.set_seed(42)
device = config.get_device()

model = torchvision.models.resnet18(
    weights=torchvision.models.ResNet18_Weights.DEFAULT
)
print(f"Its head expects {model.fc.out_features} classes (ImageNet). We want 2.")
```

- **`set_seed(42)`** — pins every random number generator so the room gets the same
  numbers you do. Worth thirty seconds: *"without this, your accuracy and mine differ by
  a point or two and we waste ten minutes wondering why."*
- **`get_device()`** — picks CUDA / MPS / CPU automatically.
- **`ResNet18_Weights.DEFAULT`** — the modern, explicit way to ask for pre-trained
  weights. The old `pretrained=True` still works but is deprecated; `DEFAULT` means
  "the best available checkpoint torchvision ships for this architecture."
- **`model.fc`** — `fc` is ResNet's attribute name for the final fully-connected layer,
  i.e. the head.

**Expect.**
```
device: mps (Apple Silicon GPU)
Loaded ResNet-18 with ImageNet weights.
Its head expects 1000 classes (ImageNet). We want 2.
```

**Say this.** *"There it is in black and white — 1000 versus 2. This model is currently
unable to answer our question, and no amount of training the rest of it fixes that."*

---

### Cell 7 — MARKDOWN — ⚠️ the ordering trap

**WHY.** This is the highest-value cell in the notebook. It is a bug that costs real
engineers real days.

**WHAT.** Two orderings of the same two operations. **One of them trains nothing at all.**

```python
# ORDERING A — CORRECT
for p in model.parameters():
    p.requires_grad = False        # freeze everything...
model.fc = nn.Linear(512, 2)       # ...then attach a NEW head
                                   # → new layers default to requires_grad=True ✓

# ORDERING B — BROKEN
model.fc = nn.Linear(512, 2)       # attach the new head first...
for p in model.parameters():
    p.requires_grad = False        # ...then freeze everything — INCLUDING the head ✗
```

**The mechanism, in one sentence:** `for p in model.parameters()` means *"every parameter
that exists right now."* In Ordering B, the new head already exists when the loop runs,
so it gets frozen along with everything else.

**Analogy — the paint and the new window.**
You are painting a room and you want to protect everything with dust sheets, except the
new window you are about to install.

- **Ordering A:** sheet everything, *then* install the window. The window is uncovered.
  Correct.
- **Ordering B:** install the window, *then* sheet everything. You just covered the
  window too. **And nothing warns you** — the room looks perfectly sheeted. You come back
  in six hours and nothing has been painted.

**The critical property:** *"Ordering B produces no error. It trains for however many
epochs you asked, prints a loss that never moves, and gives you a model at chance
accuracy."*

**Say this.** *"There is no exception, no warning, no red text. Your training loop runs
happily for two hours and produces a coin flip. This is what 'fails silently' means, and
it is why we are about to print a number after every freezing decision for the rest of
the day."*

---

### Cell 8 — CODE — prove both orderings

**WHY.** Assertion becomes evidence. Also introduces the detector they will use all day.

**WHAT / HOW.** Two builder functions, identical except for the order of two statements,
then:
```python
s = models.trainable_summary(m)
verdict = "✓ trains the head" if s.trainable > 0 else "✗ TRAINS NOTHING"
```

**Expect.**
```
A: freeze → replace head     trainable =  1,026 params   ✓ trains the head
B: replace head → freeze     trainable =      0 params   ✗ TRAINS NOTHING
```

**Say this.** *"Zero. Not a small number — zero. Every gradient in that model is
discarded. And PyTorch is completely content."*

**They will ask.** *"Why does the new layer come back as trainable in Ordering A?"*
Because `nn.Linear` — like every fresh PyTorch module — creates its parameters with
`requires_grad=True` by default. You froze the *old* parameters; the new layer never
heard about it. That default is exactly what makes Ordering A work.

---

### Cell 9 — MARKDOWN — why this matters in real life

**WHY.** To stop students filing this under "contrived teaching example".

**WHAT.** *"Ordering B is not a contrived example — it is what you get if you freeze in
one cell, then re-run an earlier cell that rebuilds the head, which happens constantly in
notebooks."*

**Say this — this is the sentence that makes them careful.** *"Nobody writes Ordering B
on purpose. You get it by scrolling up and re-running cell 6 after you already froze
things. Which every single one of us does twenty times a day."*

**The habit:** `trainable_summary()` after **every** freezing decision. `requires_grad =
False` never raises; **the parameter count is the only thing that tells you the truth.**

---

### Cell 10 — CODE — STEP 4: the optimizer over trainable parameters only

**WHY.** A second, subtler correctness point that students would otherwise skip as
boilerplate.

**WHAT / HOW.**
```python
trainable_params = [p for p in model.parameters() if p.requires_grad]
optimizer = torch.optim.AdamW(trainable_params, lr=1e-3, weight_decay=1e-4)
```

**The `filter` is not cosmetic.** Two concrete reasons — read the code comment out loud:

1. **Memory.** AdamW stores two extra tensors per parameter (momentum and variance).
   Handing it 11.2M frozen parameters allocates state for tensors you will never update —
   roughly 90 MB of pure waste.
2. **Correctness — and this one surprises people.** With **weight decay**, some optimizers
   will still **shrink frozen weights toward zero** on every step, because weight decay is
   applied to the parameter itself, not derived from its gradient. Your "frozen" backbone
   quietly decays away.

**Analogy.** Weight decay is a slow leak in the tyre. `requires_grad=False` stops you from
*steering* that wheel; it does not stop the leak. Not handing the wheel to the optimizer
at all is what stops the leak.

**Expect.**
```
optimizer is updating 1,026 parameters
model contains        11,177,538 parameters
```

**They will ask.** *"Which optimizer should I use?"* AdamW is a fine default for the head.
The choice matters far less today than the learning rate, which is Notebook 05's entire
subject.

---

### Cell 11 — MARKDOWN — ⚠️ the second silent failure: BatchNorm

**WHY.** The second trap, and the more insidious one — the parameter count **cannot**
catch this one.

**WHAT.** *"You froze every parameter. Is the backbone frozen?"* **No.**

BatchNorm layers hold `running_mean` and `running_var`. These are **buffers, not
parameters**. `requires_grad` does not apply to them. In training mode they update on
**every forward pass**, with no gradient involved at all.

So a "frozen" backbone fed your new domain **quietly drifts away from its pre-trained
calibration** — and the parameter count still says 1,026, so nothing warns you.

**Analogy — the thermostat.**
You sent all the staff home and locked the building. Nobody can change anything. But the
**thermostat is still running**, quietly recalibrating the whole building to whatever
weather is outside. You did not freeze the building; you froze the *people* in it.

**A second analogy if the first doesn't land — the camera's auto-exposure.**
BatchNorm's running stats are like a camera's automatic brightness adjustment. You locked
the lens and the focus, but auto-exposure is still tracking the scene. Point that camera
at a new kind of scene and it re-tunes itself — without you touching a single setting.

**Symptoms to memorise:**
- Validation accuracy **decays** while training accuracy is flat.
- Results **change when you change batch size** (small batches → noisier statistics).

**Say this.** *"Trap one was caught by the parameter count. Trap two is invisible to the
parameter count. That's why there are two detectors and not one."*

---

### Cell 12 — CODE — prove the BatchNorm point

**WHY.** Makes the buffer/parameter distinction concrete and hands them the fix.

**WHAT / HOW.**
```python
bn_layers = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
example = bn_layers[0]

print(f"  weight.requires_grad  = {example.weight.requires_grad}   ← frozen ✓")
print(f"  running_mean is a buffer, not a parameter: ...")
print(f"  training mode         = {example.training}   ← if True, stats still update ✗")

n = freezing.freeze_batchnorm(model)
```

- `model.modules()` walks every submodule recursively; the `isinstance` filter picks out
  the BatchNorm layers.
- The three prints show the contradiction side by side: **the weight is frozen, and the
  layer is still updating.**
- `freeze_batchnorm()` applies the actual fix: put those layers in **eval mode** and set
  **momentum = 0**. Eval mode means "use the stored statistics, do not update them";
  momentum 0 means "even if something did update them, move by nothing."

**Expect.**
```
ResNet-18 contains 20 BatchNorm2d layers.
  weight.requires_grad  = False   ← frozen ✓
  running_mean is a buffer, not a parameter: True
  training mode         = True    ← if True, stats still update ✗
freeze_batchnorm() put 20 BatchNorm layers into eval mode with momentum=0.
  training mode now     = False
⚠️  model.train() will UNDO this — it must be re-applied every epoch.
```

**The last line is the sting — do not let it scroll past.** Every standard training loop
calls `model.train()` at the top of each epoch, and `model.train()` puts **every** module
back into training mode, including the ones you just fixed. **The fix must be re-applied
inside the epoch loop, after `.train()`.** This is the single most common way people
"fix" the BatchNorm trap and still have it.

**Say this.** *"You fixed it. Then the very next line of the standard training loop
un-fixed it. If you take one debugging habit from today, take this one."*

---

### Cell 13 — MARKDOWN — ✋ Predict before you run

**WHY.** Third prediction, and question 3 teaches something genuinely non-obvious.

**WHAT.** Three questions before training a correctly-frozen model for 6 epochs on 244
images:
1. How long will one epoch take?
2. Will training accuracy reach 100%?
3. Will the **train/val gap** be large or small?

**Question 3 is the interesting one.** Prompt them: *"overfitting requires capacity, and
we have 1,026 parameters."*

**Analogy — memorising the exam.**
Overfitting is memorising the answer key instead of learning the subject. To memorise 244
answers you need somewhere to put them. With 1,026 numbers of storage, there is nowhere
to hide 244 memorised images — the model is **forced** to use the general-purpose features
underneath. **Freezing is a form of "you don't have enough memory to cheat".**

---

### Cell 14 — CODE — train it

**WHY.** The payoff: a real, working transfer-learning classifier, built by them.

**WHAT / HOW.**
```python
bundle = data.load_dataset("hymenoptera", image_size=160)
train_loader, val_loader = data.get_dataloaders(bundle, batch_size=32, seed=42)

model = models.build_model("resnet18", bundle.num_classes, pretrained=True, seed=42)
trainable = freezing.set_trainable(model, "head", freeze_bn_stats=True)
models.print_trainable_summary(model, "frozen backbone")

cfg = RunConfig(name="frozen", dataset="hymenoptera", trainable="head",
                epochs=6, batch_size=32, head_lr=1e-3, patience=None, image_size=160)
history = train.train_model(model, train_loader, val_loader, cfg)
```

Point at three things:
- **`set_trainable(model, "head", freeze_bn_stats=True)`** — this one call does the whole
  five-step recipe correctly, in the right order, including the BatchNorm fix. Now that
  they have done it longhand, the helper is trustworthy rather than magic.
- **`image_size=160`** instead of 224 — a deliberate speed compromise so the room isn't
  waiting. Mention it; it costs a little accuracy and buys a lot of classroom time.
- **`RunConfig`** — every knob in one object that gets logged with the results. That is
  why every number in this repo is reproducible.

**Expect.**
```
[frozen backbone] total=11,177,538  trainable=1,026 (0.0%)  frozen=11,176,512
[frozen backbone] trainable top-level modules: fc

epoch  1/6  train_loss=0.6476 train_acc=0.635  val_loss=0.5538 val_acc=0.706  ...  2.3s
epoch  2/6  train_loss=0.4501 train_acc=0.816  val_loss=0.3503 val_acc=0.850  ...  0.9s
...
epoch  6/6  train_loss=0.2170 train_acc=0.947  val_loss=0.2330 val_acc=0.915  ...  1.0s
```

**Answering the three predictions:** ~1 second per epoch; training accuracy reaches 0.947
not 1.000; and the gap is tiny.

**They will ask.** *"What is `|g|` in the log?"* Gradient norm — the overall size of the
update being applied. It is there so that in Notebook 05 they can *see* the enormous early
gradients that cause catastrophic forgetting.

---

### Cell 15 — CODE — plot the history

**WHY.** Curves communicate what a table of numbers does not — particularly the *shape*
of learning.

**WHAT / HOW.** `viz.plot_history(...)` draws loss, accuracy and gradient norm over
epochs, then prints three summary numbers.

**Expect.**
```
best val accuracy : 0.9150  (epoch 6)
train/val gap     : +0.0317
total time        : 7.0s
```

**Read them out.** Seven seconds. Ninety-two percent. A three-point gap. *"That is a
production-usable ants-and-bees classifier, built on a laptop, in the time it takes to
read this sentence."*

---

### Cell 16 — MARKDOWN — what you should observe

**WHY.** Names the three observations, including the underrated one.

**WHAT.**
- **Fast** — backward passes only touch one linear layer.
- **A small train/val gap (+0.03)** — with 1,026 trainable parameters there is very little
  capacity to memorise 244 images.
- **Accuracy in the low-to-mid 90s**, from a model that changed 0.009% of itself.

**The underrated point, worth dwelling on:**
> **Freezing is itself a powerful regulariser.**

Most people think of freezing purely as a way to save compute. It is *also* the strongest
anti-overfitting tool you have on a small dataset, and it costs nothing.

**Analogy.** Dropout, weight decay, augmentation — these are all ways of saying "don't
memorise". Freezing says it most bluntly: *you physically cannot memorise, because there
is nowhere to put the memory.*

---

### Cell 17 — MARKDOWN — HOW: a frozen backbone is a *preprocessor*

**WHY.** A genuine "oh!" moment that reframes what they just did.

**WHAT.** The backbone is frozen, so its output for a given image is **identical in epoch
1 and epoch 6**. Recomputing it every epoch is pure waste. So: extract features **once**,
cache them, train the head on cached vectors.

**And then the reframe:**
> With a frozen backbone, "deep learning" has collapsed into **logistic regression on 512
> numbers**.

**Analogy — the standardised form.**
The backbone is a clerk who reads every application and fills in the same 512-field form.
The clerk's judgement never changes. So why make them re-read all 244 applications every
single round? Have them fill the forms **once**, then spend all your time learning to read
the forms.

**Say this.** *"This is worth internalising: the moment you freeze a backbone, you are not
really doing deep learning any more. You are doing classical machine learning on features
a deep network happened to produce. That's why it's fast, that's why it needs so little
data, and that's why it can't overfit much."*

---

### Cell 18 — CODE — the linear probe

**WHY.** Proves the claim with a timing comparison.

**WHAT / HOW.**
```python
result = pipeline.linear_probe("hymenoptera", epochs=60)
```

**Expect.**
```
linear probe : 0.9346 in 0.4s
full loop    : 0.9150 in 7.0s
```

**Sixty epochs in 0.4 seconds** versus six epochs in 7 seconds — and slightly *better*
accuracy, because 60 cheap epochs beat 6 expensive ones for fitting a linear layer.

**The honest trade-off — do not skip this line:**
> *"Cached features cannot be augmented (the crop is frozen too)."*

Augmentation works by showing the model a randomly cropped/flipped version of each image
every epoch. If you extracted features once, you froze one particular crop forever. On
very small datasets, losing augmentation can cost more than the speed is worth.

**Say this.** *"Use the probe to get a baseline in seconds. Use the full loop when you
need augmentation. Know which one you're doing and why."*

---

### Cell 19 — MARKDOWN — 🔨 Exercise 3.1

**WHY.** First independent work, and it deliberately sets up disappointment — the
disappointment is the hook for Notebooks 04 and 05.

**WHAT.** Repeat the frozen-backbone recipe on **EuroSAT**.

**Predict first:** frozen got ~91% on ants/bees. What will it get on 10-class satellite
imagery? (Chance is 10%.)

```python
bundle = data.load_dataset("eurosat", image_size=112, train_subset=200, val_subset=100)
```

**What they will get:** roughly **69%**. Respectable against 10% chance — and **far** below
what this dataset can support (0.918 with proper fine-tuning, from Notebook 04's table).

**Say this.** *"Sixty-nine percent looks fine until you learn there were twenty-two points
sitting on the table. Notebook 04 shows you how much you're leaving; Notebook 05 shows you
how to collect it."*

**Facilitating tip.** The only lines that change are `load_dataset(...)` and the class
count — and `num_classes` comes from `bundle.num_classes` automatically. If someone is
stuck for more than three minutes, they have a path or import problem, not a concept
problem.

---

### Cell 20 — CODE — exercise workspace

Empty cell with a hint comment. Give them **8–10 minutes**. Walk the room. Solutions are
in `teaching/exercises.md`.

---

### Cell 21 — MARKDOWN — recap

**WHAT.** The five steps: **load → freeze → replace head → optimizer over trainable only →
train.**

And the two silent failures with their detectors:

| Failure | Why it's silent | Detector |
|---|---|---|
| Froze the head too (wrong ordering) | `requires_grad=False` never raises | `trainable_summary()` → 0 trainable |
| BatchNorm stats still updating | they're **buffers**, not parameters | `freeze_batchnorm()`; re-apply after every `.train()` |

**The habit to keep:** print the trainable parameter count after every freezing decision,
and record the frozen baseline before trying anything fancier.

**Say this.** *"We have been treating 'freeze the backbone' as one choice. It isn't. It's
five choices, and next we find out that the right one flips depending on your data."*

---
---

# Notebook 04 — Choosing *where* to draw the freeze line

**Duration:** 30 min · **Mode:** 🔨 Guided practice · **Cells:** 22

### The story beat

Notebook 03 treated "freeze the backbone" as a single option. Here it becomes a **dial
with five settings**, measured on both datasets — and **the verdict flips**. The
best strategy for ants and bees is the *worst* strategy for satellites. This is the
notebook that kills rules-of-thumb and replaces them with a decision procedure.

*(Cells 0–3 are the shared opening.)*

---

### Cell 4 — MARKDOWN — WHY: one rule cannot cover both datasets

**WHY.** Frames the notebook and names both failure modes up front.

**WHAT.** *"If 'always freeze the backbone' were right, this notebook would not exist."*

Freezing preserves features learned **for ImageNet**. How useful that is depends entirely
on how close your data is to ImageNet.

**The two opposite failures:**

| Mistake | Consequence |
|---|---|
| Freeze **too much** on a **far** domain | You inherit an accuracy **ceiling** you cannot train your way out of. More epochs will not help. More data will not help. |
| Freeze **too little** on a **small near** domain | You overfit, and risk destroying the features that were doing the work. |

**And the sting:** *"Both failures look like 'my accuracy is disappointing'. They need
opposite fixes."*

**Analogy — the same symptom, opposite illnesses.**
A patient says "I'm tired." That could be too little sleep or too much sedative. Same
complaint, and if you guess wrong you make it worse. Deep learning has exactly this
problem, and the accuracy number alone is the symptom, not the diagnosis.

**Say this.** *"If your only instrument is the accuracy number, you cannot tell these two
apart — and you have a fifty-fifty chance of applying the fix that makes it worse. That's
why we're going to measure a second thing."*

---

### Cell 5 — MARKDOWN — WHAT: the vocabulary of a freeze line

**WHY.** Introduces the notation used for the rest of the day and re-lands the parameter
imbalance in a way they can now act on.

**WHAT.** A freezing decision is expressed as a **string**, so a strategy is something you
can put in a config, log to a results file, and compare:

| spec | trains | ResNet-18 trainable |
|---|---|---|
| `"head"` | the classifier only | 1,026 (0.01%) |
| `"layer4+"` | deepest block + head | 8.4M (75.1%) |
| `"layer3+"` | last two blocks + head | 10.5M (93.9%) |
| `"all"` | everything | 11.2M (100%) |

The `+` means **"this block and everything after it"**.

**The point of the cell:** *"Notice how brutally non-linear that is."* One notch from
`head` to `layer4+` jumps from **0.01% to 75%**.

**Analogy — the building again.** Renovating "just the top floor" of this building is
three-quarters of the renovation. There is no gentle first step here; the steps are
enormous and uneven.

**Why strings matter (a small professional point worth 20 seconds).** Because the strategy
is a string, it lands in the results JSON next to the accuracy. Six months later you can
answer "what did we actually freeze in the run that worked?" That is the difference
between an experiment and a memory.

---

### Cell 6 — CODE — the groups, and every spec's cost

**WHY.** Turns the table into something they generated themselves.

**WHAT / HOW.**
```python
print(freezing.describe_groups(model, "resnet18"))

for spec in ["head", "layer4+", "layer3+", "layer2+", "all"]:
    m = models.build_model("resnet18", 2, pretrained=True, seed=42)
    groups = freezing.set_trainable(m, spec)
    s = models.trainable_summary(m)
    print(f"{spec:<10} → {str(groups):<52} {s.trainable_pct:>5.1f}%")
```

Note the loop builds a **fresh model each iteration** — `set_trainable` mutates the model,
so reusing one would accumulate state across specs. Small detail, real bug class.

**Say this.** *"Read the percentage column top to bottom: 0.01, 75, 94, 98, 100. Those are
your five available settings. There is nothing between 0.01 and 75."*

---

### Cell 7 — CODE — draw the freeze line

**WHY.** A picture per decision. Students who are shaky on the layer names need this to
keep up.

**WHAT / HOW.** For `head`, `layer4+` and `layer3+`, build a model, apply the spec, and
draw a diagram of which blocks are frozen versus trainable.

**Say this.** *"Run this after every decision you make today. It takes two seconds and it
means you never have to wonder what you actually froze."*

---

### Cell 8 — MARKDOWN — ✋ Predict before you run

**WHY.** Fourth prediction, and the highest-stakes one — three of the answers are
counter-intuitive.

**WHAT.** Five strategies × two datasets. Everything held fixed — same seed, data, epochs,
batch size, architecture. **Only the freeze line and learning rates change.**

The five: `scratch` · `frozen (head)` · `partial (layer4+)` · `full (naive LR)` ·
`full (safe LR)`.

| | hymenoptera (near, 244 imgs) | EuroSAT (far, 2000 imgs) |
|---|---|---|
| winner? | ____ | ____ |
| does `frozen` beat `scratch`? | ____ | ____ |
| does `full (naive LR)` beat `frozen`? | ____ | ____ |

**The third row is the one that catches people.** Insist they commit.

**Say this.** *"'Naive LR' means one learning rate for the whole model — the thing every
tutorial does, and the thing you'd write yourself without thinking. Does it beat simply
freezing? Commit to yes or no, for each dataset separately."*

---

### Cell 9 — CODE — the strategy comparison table

**WHY.** The central measurement of the entire session.

**WHAT / HOW.** Loads recorded traces for both datasets and prints a comparison table
against the `frozen (head)` baseline. Recorded, not live, because running it takes ~2
minutes on GPU and ~12 on CPU — the comment shows the one-liner to reproduce it live.

**Expect (real recorded numbers):**

| strategy | hymenoptera (near) | EuroSAT (far) |
|---|---|---|
| scratch | 0.6601 | 0.7190 |
| **frozen (head)** | **0.9150** | **0.6940** |
| partial (layer4+) | **0.9477** ← best | 0.8400 |
| full (naive LR) | 0.8366 ⚠️ | 0.8830 |
| full (safe LR) | 0.9346 | **0.9180** ← best |

**Say this while the table is on screen.** *"Find the frozen row. On the left it is nearly
the best thing you can do. On the right it is the **worst** — beaten even by training from
scratch. Same model, same code, same freeze line. Different data."*

---

### Cell 10 — MARKDOWN — what you should observe: the verdict flips

**WHY.** The single most important paragraph of the session.

**WHAT.**

**Near domain (ants/bees).**
- Frozen beats scratch by a wide margin (0.9150 vs 0.6601).
- `layer4+` adds a little on top (0.9477).
- **`full (naive LR)` lands BELOW the frozen baseline** (0.8366 vs 0.9150) — an unfrozen
  backbone at the head's learning rate actively made things **worse**.

**Far domain (EuroSAT).** Almost every relationship **inverts**:
- `frozen` is now the **worst** transfer strategy (0.6940) — beaten even by scratch (0.7190),
  because ImageNet features are a poor fit for overhead imagery.
- Unfreezing pays enormously: `layer4+` gains ~15 points, `full (safe LR)` ~22.
- `full (naive LR)` does **not** collapse here (0.8830) — with more data and a genuinely
  different domain, rewriting features is the correct thing to do.

**The lesson — say it exactly like this:**
> *"The lesson is not 'freeze' or 'fine-tune'. The same naive setting is catastrophic in
> one regime and nearly optimal in the other. That is precisely why you need a decision
> procedure rather than a rule."*

**Analogy — the medicine dose.**
The same drug at the same dose can be a cure or a poison depending on the patient. Nobody
concludes "the drug is good" or "the drug is bad". They conclude **"you must assess the
patient first."** Naive fine-tuning is that drug.

---

### Cell 11 — CODE — the same data, drawn

**WHY.** Introduces **feature drift** as the second instrument, visually paired with
accuracy.

**WHAT / HOW.** `viz.plot_strategy_comparison(...)` puts an **accuracy** panel next to a
**feature drift** panel for each dataset.

**What feature drift means, in plain language.** Run the same images through the backbone
**before** and **after** training and compare the two sets of 512-number descriptions.
Drift measures **how differently the backbone now sees the world**. 0.0 = it sees exactly
what it saw before. Large = it has been substantially rewritten.

**Analogy.** Ask the chef to describe a dish on day one and again after your training
programme. If the descriptions are word-for-word identical, you changed nothing. If they
are unrecognisable, you changed them profoundly — for better or for worse, which the
number alone cannot tell you.

---

### Cell 12 — MARKDOWN — drift is neutral

**WHY.** Prevents the wrong lesson. Students will otherwise leave believing "drift is bad".

**WHAT.** Look at the drift panel next to the accuracy panel:
- **Near domain:** the highest-drift run is the **least** accurate — the backbone was
  rewritten and what replaced it was worse. *(scratch: drift 0.453, acc 0.6601 · full naive:
  drift 0.500, acc 0.8366)*
- **Far domain:** high drift comes with **high** accuracy — the rewriting was necessary.
  *(full safe LR: drift 0.438, acc 0.9180)*

> **Drift is not good or bad by itself.** It is only meaningful against the question
> *"did the features need to change?"*

**Analogy — renovating a house.**
"We knocked down 60% of the walls." Is that good? If it was a well-designed house, you
just ruined it. If it was a badly laid-out house, that is exactly the renovation it
needed. **The number describes the amount of change, never its wisdom.**

**Say this.** *"Drift is a thermometer, not a diagnosis. It tells you the temperature. It
does not tell you whether the patient should be hot."*

---

### Cell 13 — MARKDOWN — WHAT: the second dial, learning rate per depth

**WHY.** Introduces the fix for the naive-LR collapse they just saw.

**WHAT.** When you unfreeze, you have **two populations of parameters with opposite
needs**:

- The **head** is random. It knows nothing. It needs a **large** learning rate.
- The **backbone** is already excellent. Every step is a step *away* from a good solution
  unless the gradient is genuinely informative. It needs a **tiny** one.

Using one learning rate for both is the naive default — and it is exactly what produced
the collapse on the near domain.

**Analogy — the master chef and the apprentice, in the same kitchen.**
You are coaching two people at once. The apprentice knows nothing: correct them loudly and
often, they can only improve. The master chef has twenty years of skill: shout the same
corrections at them and you don't refine them, you **overwrite** them. Same feedback, same
volume, opposite effect. **Discriminative learning rates = turning the volume down for the
expert.**

**Say this.** *"This is one line of code and it is the single highest-leverage line in
transfer learning. Everything else in Notebook 05 is secondary to this."*

---

### Cell 14 — CODE — three learning-rate schemes

**WHY.** Shows the three schemes side by side so the progression is obvious.

**WHAT / HOW.**
```python
naive = freezing.param_groups(m, head_lr=1e-3, backbone_lr=None)             # one LR everywhere
disc  = freezing.param_groups(m, head_lr=1e-3, backbone_lr=1e-5)             # head 100x backbone
decay = freezing.param_groups(m, head_lr=1e-3, backbone_lr=1e-5, layer_decay=0.75)
```

**Parameter groups** are PyTorch's mechanism for giving different parts of a model
different optimizer settings. You hand the optimizer a *list of groups*, each with its own
`lr`, instead of one flat list.

The three schemes:
1. **NAIVE** — one learning rate for everything. What you write without thinking.
2. **DISCRIMINATIVE** — head at 1e-3, whole backbone at 1e-5. **100× apart.**
3. **LAYER-WISE DECAY** — every block shallower gets multiplied by 0.75 again, so the
   learning rate falls smoothly with depth: layer4 fastest, stem slowest.

---

### Cell 15 — MARKDOWN — what layer-wise decay encodes

**WHY.** Connects the optimizer setting back to Notebook 02's hierarchy — this is the
moment the two halves of the course click together.

**WHAT.** *"Layer-wise decay encodes the hierarchy from Notebook 02 directly into the
optimizer: `stem` learns ~300× slower than `layer4`, because edge detectors are the most
general and the least worth disturbing."*

**Analogy — freezing is a light switch, decay is a dimmer.**
`set_trainable` gives you five discrete settings. Layer-wise decay gives you a **smooth
gradient** of how-much-may-each-part-change, and it maps exactly onto how general each
part is. It is the same belief as freezing, expressed continuously instead of as a binary.

**Say this.** *"Notice we haven't introduced a new idea. This is the Notebook 02 table —
general at the bottom, specific at the top — written as numbers the optimizer can read."*

---

### Cell 16 — MARKDOWN — WHAT: the other axis, dataset size

**WHY.** The decision matrix has two axes. We have hammered domain; now the other one.

**WHAT.** *"A frozen backbone fits very few parameters, so it degrades gracefully when
data is scarce; fine-tuning does not."*

**Analogy — the essay question.**
Ask a student to write 100 words and they can do it from little knowledge. Ask for 10,000
words on the same thin knowledge and they pad, repeat and invent. Fine-tuning is the
10,000-word answer: it needs the material to fill it. Freezing is the 100-word answer,
and on thin data it is the more honest one.

---

### Cell 17 — CODE — the data-size sweep

**WHY.** Turns "you need more data" into a **curve you can point at**.

**WHAT / HOW.** Loads `data_size_sweep.json` and prints val accuracy against images per
class, then plots the EuroSAT curve.

**Expect (real recorded numbers):**

| imgs/class | hymenoptera | EuroSAT |
|---|---|---|
| 5 | 0.8170 | 0.7373 |
| 10 | 0.9020 | 0.7916 |
| 25 | 0.9150 | 0.8474 |
| 50 | 0.9216 | 0.8736 |
| 100 | 0.9281 | 0.8827 |
| 200 | — | 0.8976 |

**Point at the pattern — compare two identical doublings.** EuroSAT gains **+5.4 points**
going from 5 to 10 images/class. The *same* doubling from 100 to 200 gains **+1.5 points**.
Same extra effort, less than a third of the benefit. That is a plateau forming.

On hymenoptera it is starker still: **+8.5 points** from 5 to 10 images/class, then only
**+1.3 points** across the entire stretch from 25 to 100 — **four times the data for a
seventh of the benefit** of that first doubling.

---

### Cell 18 — MARKDOWN — what you should observe

**WHY.** Converts the curve into the session's most actionable signal.

**WHAT.** Accuracy climbs steeply, then **flattens**. That plateau is **the frozen
ceiling**: past a point, extra data stops helping, because the limit is no longer how well
you can fit a linear head — it is that **the features themselves do not encode what
distinguishes your classes**.

> **When the frozen curve flattens and you still need more accuracy, that is your signal
> to unfreeze. Not a hunch — a plateau you can point at.**

**Analogy — the library, one last time.**
You are getting faster and faster at finding books. Then you stop improving. Not because
you are slow, but because **two books you need are shelved in the wrong place.** No amount
of extra practice at searching fixes a shelving problem. You have to re-shelve. Unfreezing
is re-shelving.

**Say this.** *"This is how you answer 'should I fine-tune?' without guessing. Plot frozen
accuracy against data size. If it's still climbing, get more data — it's cheaper and
safer. If it's flat, more data is wasted money and you need to unfreeze."*

---

### Cell 19 — MARKDOWN — 🔨 Exercise 4.1

**WHY.** Independent practice on the day's central decision.

**WHAT.** Sweep all five freeze lines on EuroSAT and record accuracy **and** drift.

```python
for spec in ["head", "layer4+", "layer3+", "layer2+", "all"]:
    cfg = RunConfig(name=spec, dataset="eurosat", trainable=spec, epochs=4,
                    batch_size=64, head_lr=1e-3, backbone_lr=1e-4, ...)
    trace = TransferLearningRun(cfg, bundle=bundle, verbose=False).execute()
    print(f"{spec:<10} val_acc={trace.val_acc:.4f}  drift={...:.3f}")
```

**Predict first:** does accuracy keep rising as you unfreeze more, or does it **peak
somewhere in the middle**? Why might unfreezing the `stem` be actively harmful?

**The answer to look for.** It peaks in the middle. Unfreezing the stem is harmful because
the stem holds the edge and colour detectors from Notebook 02 — the most general,
most reusable, **least improvable** part of the network. There is nothing task-specific in
it to gain, and everything to lose.

**Say this.** *"The two ends of this sweep are both wrong, for opposite reasons. Your job
is finding the middle, and the middle moves with your dataset."*

---

### Cell 20 — CODE — exercise workspace

Empty. Give them **10 minutes**. This runs live, so warn them it takes a minute or two.

---

### Cell 21 — MARKDOWN — recap

**WHAT.** Five points:
1. The freeze line is a **dial**, and ResNet-18 keeps 75% of its parameters in `layer4`.
2. **The verdict flips between datasets.** Frozen wins on near, worst on far — *measured
   both directions*.
3. **Feature drift is neutral.** High drift = failure on near, success on far.
4. When you unfreeze, head and backbone need **different learning rates** — 10–100× apart.
5. A **flattening frozen-accuracy curve** is your empirical signal to unfreeze.

**Say this.** *"We've seen full fine-tuning collapse twice now without explaining why.
Next notebook: the mechanism, and the six things that prevent it."*

---
---

# Notebook 05 — Full fine-tuning: when, and how not to destroy the model

**Duration:** 20 min · **Mode:** 👁 Demonstration · **Cells:** 24

### The story beat

*"Unfreezing the backbone takes one line. Unfreezing it without destroying it takes six
specific, boring precautions."* This notebook shows the **destruction first**, diagnoses
it, then removes it one safeguard at a time.

> ⚠️ **Read the Errata section at the top of this document before teaching this notebook.**
> Recap point 4 contradicts the notebook's own measured data.

*(Cells 0–3 are the shared opening.)*

---

### Cell 4 — MARKDOWN — WHY: when is full fine-tuning actually justified?

**WHY.** To set a high bar. Students reach for full fine-tuning by default; this cell
makes it the last resort it should be.

**WHAT.** Reach for it only when **all four** hold:

1. **Your domain is far from ImageNet** — frozen features genuinely don't encode what
   separates your classes.
2. **You have enough data** — thousands of images per class, not hundreds.
3. **The frozen and partial baselines have plateaued** — you have *measured* them.
4. **You can afford the compute.**

*"If you cannot tick all four, partial retraining is the better default."*

Note that Notebook 04 gave the evidence for criterion 3: a flattening frozen-accuracy
curve. The framework is self-referential by design — each notebook supplies the
measurement the next one needs.

**The failure this prevents — and it is stronger than usual:**
> *"Full fine-tuning on a small near-domain dataset does not merely fail to help. It
> **actively destroys** the asset you started from."*

**Analogy.** Most bad settings in machine learning waste your time. This one **damages
your starting material**. It is the difference between a wasted afternoon and a chef who
has forgotten how to hold a knife.

**Say this.** *"Four conditions, all of them. Not three. And notice that two of the four
require you to have already measured something — you cannot even evaluate this checklist
without the work we did in Notebooks 03 and 04."*

---

### Cell 5 — MARKDOWN — WHAT: catastrophic forgetting, mechanically

**WHY.** The single most important explanation in the session. Students who understand
these six steps can reason about problems they have never seen.

**WHAT.** The failure, step by step:

```
1. You attach a randomly initialised head.
2. Its predictions are garbage, so the loss is at its maximum.
3. Backprop produces LARGE gradients — and they are large because the HEAD
   is random, not because the backbone is wrong.
4. Those gradients flow back into the backbone.
5. At a head-sized learning rate (1e-3), the backbone takes large steps
   away from features that took 1.28M images to learn.
6. By the time the head is sensible, the features underneath it have been
   overwritten with noise.
```

**Step 3 is the whole insight. Say it slowly, twice.**
> *"The gradients are enormous because the head is random — not because the backbone is
> wrong. But the backbone gets punished anyway."*

**Analogy — the new manager, and it is worth telling in full.**
Day one, a brand-new manager who knows nothing about the business is put in charge of your
master chef. The manager tastes a dish and screams that it is completely wrong — because
the *manager* has no idea what "right" tastes like, not because the chef made a mistake.

The chef, being conscientious, **changes their technique** in response.

By week two the manager has finally learned what good food tastes like. But the chef has
spent two weeks rebuilding their technique around nonsense feedback, and the twenty years
of skill are gone.

**The blame is misattributed.** The head's ignorance is charged to the backbone's account.

**And the critical timing detail:**
> *"The damage happens in the first few dozen steps, before the model has learned anything
> about your task."*

**Every safeguard in this notebook is aimed at that window.** Say that explicitly — it
makes the six safeguards feel like one idea instead of six.

**They will ask.** *"Why is the head random in the first place — can't we initialise it
better?"* You can (that is essentially what warmup and head-first training achieve), but
you cannot initialise it *correctly*, because it has to learn a mapping specific to your
classes, which nobody knows in advance.

---

### Cell 6 — MARKDOWN — ✋ Predict before you run

**WHY.** The last and best prediction of the session. Four questions, each teaching a
different thing.

**WHAT.** Same 244 ants and bees. Backbone **fully unfrozen**. Only the **backbone
learning rate** varies: `1e-2` · `1e-3` · `1e-4` · `1e-5` · `1e-6`. Head LR stays 1e-3.

1. Which LR gives the **best** validation accuracy?
2. What happens at `1e-2`? (Remember: chance is 50%.)
3. What does `1e-6` converge to, and why?
4. Does **feature drift** increase or decrease with LR?

**Coach question 3 — it is the one that builds real intuition.** *"What is a backbone that
is technically unfrozen but barely allowed to move? Think about what it's equivalent to."*
Answer: a **frozen** backbone. So 1e-6 must converge to the frozen baseline. Students who
reason this out have genuinely understood the dial.

---

### Cell 7 — CODE — the learning-rate sweep table

**WHY.** The measurement that spans five orders of magnitude.

**WHAT / HOW.** Loads the recorded LR sweep and prints it against the frozen baseline for
reference.

**Expect (real recorded numbers, frozen baseline = 0.9150):**

| backbone LR | val accuracy | feature drift | verdict |
|---|---|---|---|
| 1e-2 | **0.4902** | 0.472 | ≈ chance — **destroyed** |
| 1e-3 | 0.8366 | 0.500 | **below** the frozen baseline |
| 1e-4 | **0.9412** | 0.250 | best |
| 1e-5 | 0.9346 | 0.188 | near-best |
| 1e-6 | 0.9150 | 0.188 | **exactly the frozen baseline** |

**Say this.** *"One number. Not the architecture, not the data, not the epochs — one
number, and it takes you from a coin flip to the best result of the day."*

---

### Cell 8 — CODE — plot the sweep

**WHY.** The two-curve picture is what makes "moderate drift is the sweet spot" visible.

**WHAT / HOW.** `viz.plot_lr_sweep(traces, baseline=frozen_acc)` plots accuracy and drift
against learning rate, with the frozen baseline drawn as a horizontal reference line.

**Say this.** *"The horizontal line is 'do nothing clever'. Two of these five settings are
below it. Fine-tuning is not free."*

---

### Cell 9 — MARKDOWN — what you should observe

**WHY.** Interprets all five points and lands the shape of the curve.

**WHAT.**
- At **1e-2** the model lands at roughly chance. On a 2-class problem that is a
  **completely destroyed network** — worse than the untrained backbone it started from.
- At **1e-3** — the head's learning rate, the naive default — it sits *below* the frozen
  baseline. **Unfreezing lost accuracy.**
- The optimum is **1e-4 to 1e-5**, a factor of 10–100 below the head.
- At **1e-6** it converges back to the frozen baseline **exactly** (0.9150 = 0.9150) — a
  backbone that barely moves *is* a frozen backbone.

**The shape:**
> **Accuracy peaks where drift is moderate. Too little drift and you have not adapted; too
> much and you have destroyed.**

**Analogy — the Goldilocks curve / the seasoning.**
Too little salt, the dish is bland (no adaptation). Too much, it is inedible (destruction).
The good range is narrow and in the middle, and you find it by **tasting**, not by reading
a rule. The tasting here is measurement.

**Say this.** *"This is not a curve where more is better or less is better. It's a hill,
and both slopes are failures. That's why a rule of thumb can't save you — a rule points
one direction, and you need to know which side of the hill you're on."*

---

### Cell 10 — MARKDOWN — HOW: diagnosing, rather than guessing

**WHY.** The professional core of the notebook. This is the difference between an engineer
and someone changing settings hopefully.

**WHAT.** *"Fine-tuning gave a worse number" has two possible causes needing **opposite**
fixes:

| Cause | Signature | Fix |
|---|---|---|
| **Overfitting** | large train/val gap, **low** drift | freeze more, augment, early stop |
| **Forgetting** | worse than the frozen baseline, **high** drift | lower backbone LR, warmup, unfreeze gradually |

Read the fixes column: one says *freeze more*, the other says *change how you unfreeze*.
Apply the wrong one and you move further from the answer.

**Analogy — the doctor, revisited.**
Both patients say "I'm tired." One needs more sleep; one needs less sedative. **The
accuracy number is the complaint. Drift is the blood test.** You would not prescribe from
the complaint alone.

**Say this.** *"Two things go wrong and they produce the same symptom. Without a second
measurement you're flipping a coin about which fix to apply — and both fixes make the
other problem worse."*

**WHAT (weight drift).** Weight drift is the second diagnostic. It reports, **per layer
group**, what fraction of that group's magnitude was rewritten. Where feature drift asks
"does the backbone see differently?", weight drift asks "**which part** of it changed?"

---

### Cell 11 — CODE — per-group weight and BatchNorm drift

**WHY.** Localises the damage, and sets up the two-mechanism insight in cell 12.

**WHAT / HOW.**
```python
for t in traces:
    print(f"backbone_lr={lr}  acc={t.val_acc:.4f}  feature_drift=...")
    print("   weights  : " + ...t.weight_drift...)
    print("   BN stats : " + ...t.bn_stat_drift...)
```

Two separate dictionaries, one row each, per layer group.

**Expect (real recorded numbers):**

At **1e-2** — the destroyed run:
```
weights  : stem=0.407  layer1=1.110  layer2=1.548  layer3=2.281  layer4=2.523
BN stats : stem=9.579  layer1=6.107  layer2=20.14  layer3=61.30  layer4=519.5
```

At **1e-6** — the barely-moved run:
```
weights  : stem=0.00007  layer1=0.0002  layer2=0.0003  layer3=0.0004  layer4=0.0006
BN stats : stem=0.463    layer1=0.066   layer2=0.133   layer3=0.069   layer4=0.172
```

**The number to point at:** `layer1=1.110` at 1e-2 means **more than 100% of that group's
magnitude was rewritten** — the weights moved further than their own original size. That
is not adjustment, that is replacement.

---

### Cell 12 — MARKDOWN — what you should observe (**the two-mechanism cell**)

**WHY.** Explains why there are two drift measurements, and delivers a genuinely subtle
insight most practitioners never articulate.

**WHAT — three observations, in order.**

**1. At the largest LR the damage reaches the shallow layers.** Weight drift is large even
in the **`stem`**, whose edge detectors were the most general and reusable part of the
entire network. *"Destroying those is what the word 'catastrophic' refers to."*

**2. As LR falls, weight drift falls roughly in proportion.** By 1e-6 the backbone has
barely moved.

**3. Now compare the two rows — this is the payoff.** At the smallest learning rates
weight drift is essentially **zero** — but **BN stat drift is not** (stem = 0.463 at 1e-6,
where weight drift is 0.00007).

**Why that happens:** these runs set `trainable="all"`, so **no group was frozen**, so the
running statistics kept adapting to the new domain on every forward pass — **with no
gradient involved at all.**

> **Weights move because of learning rates. Buffers move because of forward passes.**

Reading them together tells you **which mechanism** changed your model:

| weight drift | BN drift | diagnosis |
|---|---|---|
| high | low | gradient updates — tune the learning rate |
| ~0 | high | **the BatchNorm trap from Notebook 03** |
| ~0 | ~0 | genuinely frozen |

**Analogy — two ways the house changed.**
Someone **renovated** it (weights — deliberate, driven by your learning rate), or it
**settled and weathered** (BatchNorm — passive, driven merely by standing in a new
climate). Both change the house. Only one of them is something you did. If you don't
measure both, you'll try to fix weather by hiring a builder.

**Say this.** *"This is the notebook-03 trap, caught in the wild by an instrument. That's
why they're two separate columns and not one."*

---

### Cell 13 — CODE — the BatchNorm question, isolated

**WHY.** A clean controlled experiment: identical runs differing **only** in whether the
running statistics were frozen. Same trainable parameter count in both.

**WHAT / HOW.** Loads `batchnorm_trap` traces, run at `batch_size=16` (small batches →
noisy BN statistics, which is when this matters most).

**Expect (real recorded numbers):**

| | BN frozen | BN adapting | difference |
|---|---|---|---|
| hymenoptera | 0.9020 | 0.9216 | **+2.0 pts** |
| eurosat | 0.6760 | 0.8490 | **+17.3 pts** |

---

### Cell 14 — MARKDOWN — what you should observe (**and it reverses expectation**)

**WHY.** Deliberately overturns the lesson students *think* they learned in Notebook 03.
This is the most intellectually honest cell in the package — do not soften it.

**WHAT.** Letting the running statistics **adapt helped on both datasets** — modestly on
the near domain (+2.0), substantially on the far one (+17.3).

**Why:** recalibrating to your data's brightness and contrast distribution is **free
domain adaptation**. It costs **zero trainable parameters** and requires **no gradient**.

**Analogy — the thermostat, redeemed.**
In Notebook 03 the thermostat quietly re-tuning itself was the villain. Here it turns out
that if you moved the building to a genuinely different climate, **you wanted the
thermostat to re-tune.** The villain was never the thermostat. The villain was that
**you didn't know it was running.**

**So the lesson is NOT "always freeze BatchNorm".** The three real problems are:

- Both runs report the **identical trainable parameter count**, so nothing in your setup
  distinguishes them.
- Your **"frozen baseline" is not frozen**, so every comparison against it is confounded.
- Your results **shift with batch size**, because small batches give noisy statistics.
- **You did not *decide* any of this — it happened to you.**

**Say this — the line to end on.** *"Make it explicit with `freeze_bn_stats=...`, and
report which way you chose. The sin was never the setting. The sin was not knowing there
was a setting."*

**They will ask.** *"So which should I use?"* Adapting usually helps when your domain is
far and your batches are reasonably large. Freezing is safer with small batches or when
you need a clean frozen baseline. Decide, record it, and be able to say which you picked.

---

### Cell 15 — MARKDOWN — WHAT: the six safeguards

**WHY.** Collects everything into the checklist they take to work.

**WHAT.** Each one targets a specific failure from cell 5's six-step mechanism:

| Safeguard | What it prevents |
|---|---|
| **Discriminative LRs** | head-sized gradients reaching the backbone |
| **LR warmup** | the first, largest, least-informed steps landing at full LR |
| **Layer-wise LR decay** | disturbing early layers, whose features are most general |
| **Gradual unfreezing** | exposing the backbone before the head has settled |
| **Early stopping + restore-best** | shipping an overfit final epoch |
| **Gradient clipping** | one bad batch producing an enormous update |

**Analogy — seatbelt, airbag, crumple zone.**
None of these makes the car faster. Every one of them addresses a **specific way people
get hurt**. And notice the first four all protect the **same window** — the first few
dozen steps, when the head is random and loud.

**Say this.** *"Read the right-hand column, not the left. Nobody remembers six technique
names. Everybody remembers 'this is the one that stops the random head from shouting at
the backbone.'"*

---

### Cell 16 — CODE — print the checklist

**WHY.** A takeaway artifact, available inside the library so they can call it at work.

**Expect.**
```
Before you unfreeze a backbone, confirm all six:
  1. Head trained first?          Train the head alone for 1-2 epochs, or use warmup.
  2. Backbone LR reduced?         10-100x below the head LR. Never the same value.
  3. BatchNorm decided?           Not "frozen" — DECIDED. ...
  4. Validation split honest?     Untouched by augmentation, never trained on.
  5. Early stopping armed?        Plus restore-best, or you will ship the overfit epoch.
  6. Frozen baseline recorded?    You cannot claim fine-tuning helped without the
                                  number it has to beat.
If you cannot tick all six, partial retraining is the better default.
```

**Say this.** *"Item 3 says 'decided', not 'frozen' — that's the cell-14 lesson baked into
the tool. And item 6 is the one people skip and then can't defend their own results."*

---

### Cell 17 — MARKDOWN — HOW: does gradual unfreezing rescue a bad learning rate?

**WHY.** Sets up an experiment designed to test a **tempting and wrong** intuition. Let the
room believe the hope before you break it.

**WHAT.** *"A natural hope: if the damage happens when the backbone is first exposed to a
random head's gradients, maybe **delaying** that exposure is enough — no need to touch the
learning rate at all."*

Three runs, 10 epochs, same data and seed. Schedule: head only → `layer4+` at epoch 4 →
`layer3+` at epoch 7.

| run | order | backbone LR |
|---|---|---|
| all-at-once (naive LR) | everything from epoch 0 | 1e-3 |
| gradual (naive LR) | staged | 1e-3 |
| gradual + discriminative LR | staged | **1e-5** |

**Predict:** does the middle run — **ordering alone, no LR change** — fix the problem?

**Say this.** *"Show of hands: who thinks waiting until the head has settled is enough on
its own? It's a genuinely reasonable hypothesis. Let's test it."*

---

### Cell 18 — CODE — the gradual-unfreezing results

**WHY.** Delivers the answer, including a per-epoch table that shows *exactly* when things
went wrong.

**WHAT / HOW.** Prints a summary table, then for each gradual run an epoch-by-epoch table
marking the unfreeze events, so you can see the effect of each one.

**Expect (real recorded numbers):**

| run | final | best | best epoch | drift |
|---|---|---|---|---|
| all-at-once (naive LR) | 0.6275 | 0.8366 | 6 | 0.515 |
| gradual (naive LR) | 0.6863 | 0.8824 | **3** | 0.488 |
| gradual + discriminative LR | 0.8366 | 0.8889 | 4 | **0.005** |

And the per-epoch validation loss for the two gradual runs — **this is the money data**:

| epoch | trainable | gradual (naive LR) val_loss | gradual + disc LR val_loss |
|---|---|---|---|
| 1 | head | 0.55 | 0.55 |
| 2 | head | 0.35 | 0.35 |
| 3 | head | 0.31 | 0.31 |
| 4 | **layer4+ ← UNFROZE** | **3.54** | 0.26 |
| 5 | layer4+ | 7.83 | 0.31 |
| 6 | layer4+ | 15.15 | 0.25 |
| 7 | **layer3+ ← UNFROZE** | **31.15** | 0.38 |
| 8 | layer3+ | 37.19 | 0.31 |
| 9 | layer3+ | 21.51 | 0.39 |
| 10 | layer3+ | **76.21** | 0.43 |

---

### Cell 19 — MARKDOWN — what you should observe: the rescue does **not** happen

**WHY.** Corrects the intuition, and delivers the notebook's most quotable line.

**WHAT.**

> **Ordering alone does not fix a bad learning rate.**

- **gradual at the naive LR** barely improves on all-at-once. Worse — look at **when** its
  best epoch occurs: **epoch 3, before the first unfreeze**, while it was still training
  the head alone. Every unfreeze event after that made it worse. *At a 1e-3 backbone LR,
  unfreezing never helped at any point in the run.*
- **`val_loss` explodes by orders of magnitude after each unfreeze** (0.31 → 3.54 → …→
  76.21) while *training* accuracy keeps climbing. That divergence is the signature of the
  backbone being rewritten into something that fits the training set and generalises worse.
- **gradual + discriminative LR** is stable: validation loss stays flat (0.25–0.43),
  accuracy holds, and feature drift is **~0.005** — the backbone was essentially preserved
  while the head did the work.

**The correction — say it verbatim:**
> *"Gradual unfreezing is a **complement** to a correct learning rate, **not a substitute**
> for one. It controls **when** the backbone is exposed; the learning rate controls **how
> hard it is hit** when that happens. Get the second one wrong and the first only postpones
> the damage."*

**Analogy — back to the new manager.**
Gradual unfreezing = *"don't let the new manager near the chef for the first two weeks."*
Sensible. But if, when they finally meet, the manager still **screams** — you have not
solved anything. You delayed it. **Discriminative learning rates are teaching the manager
to speak quietly**, and that is the fix that actually works.

**The bonus point, worth 30 seconds:**
> *"Every one of these runs peaked well before its final epoch."*

All three: best at epoch 6, 3, and 4 out of 10. Two of the three **threw the good model
away** by continuing to train. That is the argument for `patience` + `restore_best=True`
in one picture.

**A reading note for the table.** The `params` column for the gradual runs shows the
trainable share at **epoch 0** (head only, 1,026), because that is when it is recorded.
The `trainable` column of the epoch table is the honest per-epoch picture. Flag this or
somebody will spend five minutes confused.

> ⚠️ **Instructor note.** This cell is correct and the data supports it. **Notebook 05's
> Recap (cell 23) states the opposite** and is wrong — see the Errata at the top.

---

### Cell 20 — MARKDOWN — HOW: the same story on the far domain

**WHY.** Restores balance. Two thirds of this notebook has shown fine-tuning failing;
students need to see the regime where it is the right answer.

**WHAT.** *"Everything above used ants and bees, where fine-tuning was mostly a liability.
On EuroSAT the calculus changes: the features genuinely need to be rewritten."*

---

### Cell 21 — CODE — the EuroSAT LR sweep

**WHY.** The mirror-image measurement.

**Expect (real recorded numbers, frozen baseline = 0.6940):**

| backbone LR | val accuracy | vs frozen baseline |
|---|---|---|
| 1e-2 | 0.5650 | **below** |
| 1e-3 | 0.8830 | +18.9 |
| 1e-4 | **0.9530** | **+25.9 ← best** |
| 1e-5 | 0.9240 | +23.0 |
| 1e-6 | 0.8620 | +16.8 |

**Compare the two sweeps side by side** — this is the clearest single comparison of the day:

| backbone LR | near (hymenoptera) | far (EuroSAT) |
|---|---|---|
| 1e-3 (naive) | 0.8366 — **below** its baseline | 0.8830 — **+18.9 above** its baseline |
| 1e-6 (barely moves) | 0.9150 — **equals** its baseline | 0.8620 — **+16.8 above** its baseline |

---

### Cell 22 — MARKDOWN — what you should observe

**WHY.** The final principle of the notebook: safeguards are insurance, and premiums scale
with what you have to lose.

**WHAT — the accurate version** (see Errata items 2 and 3; the notebook's wording
overstates this):

- **Every reasonable choice (1e-3 through 1e-6) comfortably beats the frozen baseline** —
  by 17 to 26 points. On the near domain, two of the five settings were *below* it. The
  extreme setting `1e-2` still fails on both (0.5650, below the 0.6940 baseline) — no
  learning rate is so large that domain distance excuses it.
- **The curve is far more forgiving.** On the near domain, moving from the best LR to the
  naive one costs **10.5 points**. On the far domain the same move costs **7.0 points**,
  from a much higher floor. When the pre-trained features are genuinely wrong for your
  data, **there is less to protect and more to gain.**

**The principle — this is the sentence to keep:**
> **The safeguards are not a universal tax. They are insurance whose premium is worth
> paying in proportion to how good your starting features already are.**

**Analogy — insuring the car.**
You insure a new car heavily and a scrapyard runabout lightly. Not because insurance is
good or bad, but because **the value of what you're protecting differs.** On the near
domain your starting features are a new car. On the far domain they are a runabout that
needs rebuilding anyway.

**Say this.** *"Ask 'how good is what I'm starting from?' If the answer is 'excellent',
protect it obsessively. If the answer is 'barely relevant', stop being precious and
retrain it."*

---

### Cell 23 — MARKDOWN — recap ⚠️

**WHY.** Consolidation and the bridge to Notebook 06.

**WHAT — points 1, 2, 3 and 5 are correct:**
1. Catastrophic forgetting is caused by a **random head's large early gradients** reaching
   a pre-trained backbone at a head-sized learning rate.
2. The backbone LR is the single most consequential knob: on the near domain it spans
   chance-level (0.4902) to best-in-class (0.9412) — *measured across 5 orders of magnitude*.
3. **Diagnose before fixing.** High drift + below-baseline = forgetting. Low drift + large
   train/val gap = overfitting.
5. BatchNorm statistics drift even when weights do not — visible at `1e-6`, where layer4
   weight drift is 0.0006 but feature drift is 0.188. *(Verified against the data.)*

**⚠️ Point 4 as printed is WRONG.** It says *"Gradual unfreezing rescues even a naive
learning rate, because it protects the first few dozen steps."* The notebook's own cell 19
and the recorded data both show the opposite: the naive-LR gradual run peaked at **epoch
3, before its first unfreeze**, and its validation loss ended at **76.21**.

**Teach this instead:**
> 4. **Gradual unfreezing does not rescue a bad learning rate.** It controls *when* the
>    backbone is exposed; the learning rate controls *how hard it is hit*. It is a
>    complement to a correct LR, never a substitute.

**Say this.** *"If you remember one thing from this notebook, make it the learning rate.
The other five safeguards together do less work than that one number."*

---
---

# Notebook 06 — The decision framework, and debugging a bad run

**Duration:** 10 min · **Mode:** 👁 Demonstration + wrap-up · **Cells:** 18

### The story beat

*"Everything measured today, assembled into something you can apply on Monday to a dataset
nobody in this room has seen."* Nothing new is taught here. This notebook's entire job is
**transfer to their own work**. Keep the energy up; do not let it feel like an epilogue.

*(Cells 0–3 are the shared opening.)*

---

### Cell 4 — MARKDOWN — the decision matrix, now filled in

A one-line header. Its purpose is the **callback**: the empty matrix from Notebook 01 cell
12 is about to get numbers. Say *"remember this from two hours ago?"* and scroll back if
you have time.

---

### Cell 5 — CODE — the full results grid

**WHY.** Every measurement of the day, in one table, with the winner named per dataset.

**WHAT / HOW.** Loads both strategy trace files, prints a strategy × dataset grid, then
computes `max(..., key=lambda t: t.val_acc)` per dataset.

**Expect (real recorded numbers):**

| strategy | hymenoptera (near) | eurosat (far) |
|---|---|---|
| scratch | 0.6601 | 0.7190 |
| frozen (head) | 0.9150 | 0.6940 |
| partial (layer4+) | **0.9477** | 0.8400 |
| full (naive LR) | 0.8366 | 0.8830 |
| full (safe LR) | 0.9346 | **0.9180** |

```
Best strategy per dataset:
  hymenoptera (NEAR, 244 imgs, 2 cls)   → partial (layer4+) (0.9477)
  eurosat (FAR, 2000 imgs, 10 cls)      → full (safe LR) (0.9180)
```

**Say this.** *"Two datasets. Two different winners. Nothing about the code changed. If
you'd picked one favourite strategy this morning, you'd be wrong half the time."*

**Worth noting out loud.** The near-domain winner is **not** pure freezing — it is
`layer4+`. Freezing is the right *default* and the right *baseline*, not automatically the
right final answer.

---

### Cell 6 — MARKDOWN — the framework

**WHY.** The deliverable of the entire session.

**WHAT.**

```
                        SMALL dataset                 LARGE dataset
 NEAR domain     │  FREEZE the backbone.      │  Fine-tune layer4+.        │
 (ImageNet-like) │  Train the head only.      │  Discriminative LRs        │
                 │  ← ants/bees lives here    │  (head 10-100x backbone).  │
 FAR domain      │  Freeze early blocks,      │  FULL fine-tune.           │
 (satellite,     │  train layer3+ / layer4+.  │  Low backbone LR + warmup  │
  medical, …)    │  Augment hard.             │  + layer-wise decay.       │
                 │                            │  ← EuroSAT lives here      │
```

**And the actionable part — three cheap measurements, in this order:**

1. **Nearest-centroid accuracy on frozen features.** 30 seconds, no training. High
   relative to chance → near domain. *(Notebook 02)*
2. **Frozen-backbone accuracy vs dataset size.** If the curve has flattened, more data will
   not help and you need to unfreeze. *(Notebook 04)*
3. **The frozen baseline itself.** Record it. **Nothing you try later means anything
   without it.**

**Say this.** *"Three measurements, all cheap, all before you train anything serious. Total
cost: a few minutes. They tell you which box you're in, whether you've hit the ceiling, and
what number everything else has to beat."*

**Analogy — the diagnosis before the prescription.**
No competent doctor prescribes before examining. These three measurements are the
examination. Most people skip straight to prescribing.

---

### Cell 7 — MARKDOWN — debugging a bad run

**WHY.** Turns everything into a procedure they can follow when tired and under pressure.

**WHAT.** *"You fine-tuned. The number is disappointing. Do **not** change three things and
re-run."*

```
    disappointing val accuracy
              │
              ├─ Is it below your FROZEN baseline?
              │     ├─ YES → measure feature drift
              │     │         ├─ drift HIGH  → CATASTROPHIC FORGETTING
              │     │         │                fix: backbone LR ÷100, warmup,
              │     │         │                     gradual unfreezing
              │     │         └─ drift LOW   → optimisation problem
              │     │                          fix: check head LR, more epochs,
              │     │                               confirm head was reinitialised
              │     └─ NO → is the train/val gap large?
              │              ├─ YES → OVERFITTING
              │              │        fix: freeze more, augment, early stop
              │              └─ NO  → did val peak then decline?
              │                       └─ YES → you trained past the good model
              │                                fix: early stopping + restore_best
              └─ Still stuck? Check the silent failures:
                    · trainable_summary() — did the freeze take effect?
                    · BatchNorm — are frozen stats actually frozen?
                    · head — was it reinitialised for YOUR class count?
```

**The "do not change three things" point deserves 30 seconds.** If you change three things
and it improves, you have learned **nothing** — you don't know which one helped, or whether
two helped and one hurt. Change one thing. Measure. That is the whole scientific method,
and it is the most-violated rule in applied ML.

**Note the very first branch:** *"Is it below your FROZEN baseline?"* You cannot even
**enter** this tree without the baseline. That is why it is item 6 on the safeguards
checklist and item 3 in the framework.

**`evaluate.diagnose()` implements this** — the tree is executable, not just a picture.

**Say this.** *"Print this out. Put it next to your monitor. In six months, when a
fine-tune disappoints at 6pm on a Friday, you will not reason from first principles — you
will follow a tree. Make sure it's this one."*

---

### Cell 8 — CODE — diagnose the deliberately-broken run

**WHY.** Shows the tree working on a real failure.

**WHAT / HOW.** Takes the `backbone_lr=1e-2` run from the LR sweep — the one that landed at
chance — and diagnoses it *"as if it had just landed on your desk."*

```python
bad = next(t for t in traces if t.config["backbone_lr"] == 1e-2)
history = train.History(**{k: v for k, v in bad.history.items()
                           if k in train.History.__dataclass_fields__})
print(evaluate.diagnose(history, baseline_acc=frozen_acc, drift=bad.feature_drift))
```

The dictionary-comprehension line just reconstructs a `History` object from the stored
JSON, keeping only the fields the dataclass declares. It is plumbing — do not spend time
on it.

**Expect.** A diagnosis naming **catastrophic forgetting**: accuracy (0.4902) far below the
frozen baseline (0.9150), with high feature drift (0.472).

**Say this.** *"We know the answer here because we broke it on purpose. That's the point —
you validate a diagnostic on a case where you already know the truth, then you trust it on
cases where you don't."*

---

### Cells 9–10 — MARKDOWN + CODE — the healthy run, for contrast

**WHY.** *"So the contrast is visible rather than asserted."* A diagnostic that says
"broken" for everything is useless. You must show it saying "fine."

**WHAT / HOW.** Same code, `backbone_lr=1e-4` — accuracy 0.9412, above the frozen baseline,
moderate drift 0.250.

**Say this.** *"Same tool, same dataset, same architecture — and it comes back clean. It
discriminates. That's what makes it worth running."*

---

### Cells 11–12 — MARKDOWN + CODE — the checklist to take with you

Reprints the six safeguards from Notebook 05 cell 16. Deliberate repetition — this is the
last thing they see before the wrap-up. Read items **3** and **6** aloud one more time:
BatchNorm **decided**, and the frozen baseline **recorded**.

---

### Cell 13 — MARKDOWN — cost, not just accuracy

**WHY.** Corrects a widespread and expensive misconception, and one that will come up in
their first real project conversation.

**WHAT.**
> **Freezing changes TRAINING cost. It does not change INFERENCE cost.**

A frozen-backbone model and a fully fine-tuned one of the same architecture have
**identical latency at serving time** — the same layers run either way. If your constraint
is deployment cost, the lever is a **different architecture**, not a different freezing
strategy.

**Analogy — the driving lessons.**
Freezing is about **how much of the car you rebuild in the workshop**. Inference is
**driving it**. However much or little you rebuilt, the car that leaves the garage has the
same engine and burns the same fuel per mile. If you want better mileage, you need a
**different car**, not a different repair schedule.

**Say this.** *"Someone will tell you 'we froze the backbone so the model is lighter.' It
is not. It is exactly the same model at serving time. Freezing saved you training money,
not serving money."*

---

### Cell 14 — CODE — measure inference latency

**WHY.** Sets up a second, sharper misconception — deliberately.

**WHAT / HOW.**
```python
for arch in ["resnet18", "mobilenet_v3_small"]:
    m = models.build_model(arch, num_classes=2, pretrained=True)
    lat = evaluate.inference_latency(m, image_size=160, batch_size=1, runs=20)
    print(f"{arch:<22}{params:>12,} params   {lat['median_ms']:>7.1f} ms/image")
```

**Expect.** MobileNetV3-Small has ~7× **fewer** parameters — and on GPU/MPS at batch size 1
it may well measure **slower**. Numbers vary by machine; that variability is the lesson.

**Do not pre-empt the surprise.** Run it, let them read it, let someone say "that's wrong".

---

### Cell 15 — MARKDOWN — ⚠️ read that output carefully

**WHY.** The last conceptual point of the day, and it rhymes with the first — *"more
parameters ≠ better"* becomes *"fewer parameters ≠ faster."*

**WHAT.** Two reasons the small model can be slower:

- **Parameter count is not latency.** MobileNet trades dense convolutions for many small
  **depthwise-separable** ones. That cuts FLOPs and memory enormously, but produces **more
  kernel launches**.
- **On a GPU at batch size 1**, launch overhead dominates and the many-small-ops design
  loses. On the mobile ARM CPUs it was **designed for**, it wins decisively.

**Analogy — the delivery vans.**
One lorry carrying 100 parcels versus 100 mopeds carrying one each. The mopeds use far less
fuel per parcel. But every moped needs a driver to start, park and sign. **On a motorway
(GPU, big batches) the lorry wins. In a dense old city (mobile CPU) the mopeds win.** Same
vehicles, opposite verdicts, and the parcel count told you nothing.

**The lesson:**
> *"'Smaller model' is not a synonym for 'faster model'. Latency is a property of an
> architecture **on specific hardware at a specific batch size** — so measure it on your
> target, rather than inferring it from a parameter count."*

**Say this.** *"This is the same class of error we opened the session with. This morning:
more trainable parameters isn't more capability. Now: fewer parameters isn't more speed.
Parameter count is a weak proxy for almost everything you actually care about — measure the
thing you care about."*

---

### Cell 16 — MARKDOWN — 🔨 Capstone: apply this to your own data

**WHY.** The handoff. This is the sequence they run on Monday.

**WHAT.**
1. **Place your dataset.** Frozen-feature nearest-centroid check. Near or far? How many
   images per class?
2. **Get the frozen baseline.** `pipeline.linear_probe(...)`. **Record the number.**
3. **Check the ceiling.** Sweep dataset size. Has the curve flattened?
4. **If yes, unfreeze one block** (`layer4+`) with a backbone LR **10–100× below the head**.
   Measure again.
5. **Only then consider full fine-tuning**, and only with the six safeguards.
6. **Diagnose every disappointing result** before changing anything.

**Say this.** *"Notice steps 1 to 3 involve no fine-tuning at all, and cost a few minutes.
Most people start at step 5. That's the difference this session is trying to make."*

Point them at `teaching/exercises.md` (graded practice) and `teaching/learner_handout.md`
(take-home reference).

---

### Cell 17 — MARKDOWN — the one takeaway

**WHY.** Close the loop that opened in Notebook 01 cell 1.

**WHAT.**
> **Pre-trained weights are a fragile asset you are borrowing. What you freeze, how fast
> you learn, and when you stop either preserve them or destroy them — downloading the model
> is the easy part.**

Three things worth remembering from what was **measured**:

1. **A frozen backbone training 1,026 parameters beat a from-scratch model training 11.2M
   by ~25 points** on small near-domain data. *More trainable parameters is not more
   capability.*
2. **The same naive learning rate was catastrophic on one dataset (0.8366, below its
   baseline) and nearly optimal on the other (0.8830, +18.9 above its baseline).** *This is
   why you need a decision procedure, not a rule.*
3. **Both failure modes look identical from the accuracy number alone.** Measuring drift is
   what tells you which one you have — *and they need opposite fixes.*

**How to close the session.** Return to the chef. *"You hired someone with twenty years of
skill. Everything today was about how to teach them your menu without making them forget
how to cook. Downloading the model was hiring them. Everything that matters is what you do
in their first week."*

---
---

## Appendix A — The analogy set, collected

Keep these consistent across all six notebooks. Switching metaphors mid-session is what
loses a non-technical audience.

| Concept | Analogy |
|---|---|
| Pre-trained model | A master chef hired from a famous restaurant |
| Backbone | Their cooking skills — transferable to any kitchen |
| Head | Their old restaurant's menu — worthless to you, bin it |
| Layer hierarchy | Learning to read: letters → words → phrases → legal jargon |
| Feature vector (512 numbers) | A 512-question survey filled in about every image |
| Feature space | A library; the backbone shelved the books |
| Linear head | *"Everything left of this aisle is fiction"* |
| Unfreezing | Re-shelving the library |
| Freezing | *"Cook my menu with the skills you already have"* |
| Learning rate | How loudly you correct someone |
| Discriminative LRs | Shout at the apprentice, whisper to the master |
| Catastrophic forgetting | A clueless new manager screaming at the chef on day one |
| BatchNorm running stats | The thermostat you forgot was still running |
| Ordering trap (freeze/replace) | Sheeting the room *after* installing the new window |
| Feature drift | How differently the chef describes the same dish afterwards |
| Drift is neutral | *"We knocked down 60% of the walls"* — good or bad depends on the house |
| Frozen ceiling / plateau | You search faster and faster, but two books are mis-shelved |
| The six safeguards | Seatbelt, airbag, crumple zone |
| Safeguards scale with value | You insure a new car heavily, a runabout lightly |
| Ill-posed problem | An 11.7M-blank exam with only 244 clues |
| Compare against chance | 80% on true/false vs 80% on ten-option multiple choice |
| Overfitting | Memorising the answer key instead of learning the subject |
| Params ≠ latency | One lorry vs a hundred mopeds |

---

## Appendix B — Every measured number, in one place

All values recorded by `scripts/run_benchmarks.py`; regenerate any time.

**Strategy comparison** (`strategies_*.json`)

| strategy | trainable | near acc | far acc |
|---|---|---|---|
| scratch | 100% | 0.6601 | 0.7190 |
| frozen (head) | 0.01% | 0.9150 | 0.6940 |
| partial (layer4+) | 75.1% | **0.9477** | 0.8400 |
| full (naive LR 1e-3) | 100% | 0.8366 | 0.8830 |
| full (safe LR 1e-5) | 100% | 0.9346 | **0.9180** |

**Backbone LR sweep** (`lr_sweep_*.json`) — baselines: near 0.9150, far 0.6940

| backbone LR | near acc | near drift | far acc | far drift |
|---|---|---|---|---|
| 1e-2 | 0.4902 | 0.472 | 0.5650 | 0.616 |
| 1e-3 | 0.8366 | 0.500 | 0.8830 | 0.626 |
| 1e-4 | **0.9412** | 0.250 | **0.9530** | 0.517 |
| 1e-5 | 0.9346 | 0.188 | 0.9240 | 0.439 |
| 1e-6 | 0.9150 | 0.188 | 0.8620 | 0.422 |

**Domain readiness** (`domain_readiness.json`)

| dataset | chance | nearest centroid | linear probe | lift |
|---|---|---|---|---|
| hymenoptera | 0.500 | 0.9631 | 0.9346 | **0.926** |
| eurosat | 0.100 | 0.8110 | 0.8976 | **0.790** |

**BatchNorm trap** (`batchnorm_trap.json`, batch_size=16, identical param counts)

| dataset | BN frozen | BN adapting | delta |
|---|---|---|---|
| hymenoptera | 0.9020 | 0.9216 | **+2.0 pts** |
| eurosat | 0.6760 | 0.8490 | **+17.3 pts** |

**Gradual unfreezing** (`gradual_unfreezing.json`, 10 epochs)

| run | final | best | best epoch | drift | final val_loss |
|---|---|---|---|---|---|
| all-at-once (naive LR) | 0.6275 | 0.8366 | 6 | 0.515 | 2.99 |
| gradual (naive LR) | 0.6863 | 0.8824 | **3** | 0.488 | **76.21** |
| gradual + discriminative LR | 0.8366 | 0.8889 | 4 | **0.005** | 0.43 |

**Data-size sweep** (`data_size_sweep.json`, frozen backbone / linear probe)

| imgs per class | hymenoptera | eurosat |
|---|---|---|
| 5 | 0.8170 | 0.7373 |
| 10 | 0.9020 | 0.7916 |
| 25 | 0.9150 | 0.8474 |
| 50 | 0.9216 | 0.8736 |
| 100 | 0.9281 | 0.8827 |
| 200 | — | 0.8976 |

---

## Appendix C — Timing and facilitation

| Notebook | Planned | Hands on keyboard? | If you are running late |
|---|---|---|---|
| 01 Why | 15 min | No | Keep the prediction (cell 5). Cut cells 9–10. |
| 02 What it knows | 15 min | No | Keep cells 6–7 (filters) and 13–14 (feature space). Cut cell 15. |
| 03 Partial retraining | 30 min | **Yes** | **Protect this one.** Cut the exercise before cutting cells 7–12. |
| 04 Freeze line | 30 min | **Yes** | Keep cells 9–10 (the flip). Cut the exercise, cut cell 17. |
| 05 Full fine-tuning | 20 min | No | Keep cells 5, 7, 9. Cut 17–19 (gradual) if forced. |
| 06 Framework | 10 min | No | Keep cells 6 and 7. Cut cells 13–15 (latency). |

**The five predictions — never cut these.** They are the load-bearing structure of the day:
NB01 c5 · NB02 c9 · NB03 c13 · NB04 c8 · NB05 c6.

**If you can only teach three things:**
1. Frozen (1,026 params) beat scratch (11.2M) by 25 points. *(NB01 c6)*
2. The verdict flips between datasets. *(NB04 c9–10)*
3. The backbone learning rate spans chance to best-in-class. *(NB05 c7)*
