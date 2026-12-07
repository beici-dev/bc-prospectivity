# Finding porphyry copper with 65,000 public stream-sediment samples: four traps and one instructive failure

I mapped porphyry-Cu prospectivity across British Columbia using only public data. The model reaches
AUC 0.876 under spatial block cross-validation, and the top 10% of ranked area captures 62.7% of known
occurrences — a 6.3x lift over random.

But the headline number is the least interesting part. What follows is what I got wrong on the way
there, each measured with a controlled ablation.

---

## The data

| Dataset | Source | Size |
| --- | --- | --- |
| Regional Geochemical Survey | BCGS GeoFile 2020-08 | 65,008 samples, 133 analytical columns |
| MINFILE occurrences | DataBC | 15,142 deposits and prospects |
| National Geochemical Survey | USGS OFR 2004-1001 | 74,408 sites (pilot only) |

The survey covers more than 80% of the province. The occurrence database carries a full genetic
classification, which lets you model deposit types separately instead of a generic "ore / no ore".

---

## Trap 1: a negative sign means two different things

Open the table and the first thing you see is this:

```
Mo_INA_PPM = -1        W_INA_PPM = -1        LONG = -119.94
```

The first two are **below detection limit**, and the absolute value is that limit. The third is a
**west longitude**.

I assumed this was fatal. It is not, and the ablation says so:

| Model | Detection limits handled | Raw negatives | Difference |
| --- | ---: | ---: | ---: |
| Gradient-boosted trees | 0.876 | 0.877 | **+0.001** |
| Logistic regression | 0.868 | 0.837 | **-0.031** |

**Trees are immune.** They only care about the ordering of a feature, and replacing one constant
with another constant moves no split point.

So the widely repeated warning — never feed negative concentrations to a model — is true for linear
models, neural networks, and anything distance-based. For gradient-boosted trees it is simply false.

What *is* universal: if you take logs, `log(-1)` is NaN, and pandas will drop those rows without
telling you. That is how detection limits become silent data loss.

---

## Trap 2: random splits are self-deception

This is the one that matters.

| Split | AUC | Top-10% capture |
| --- | ---: | ---: |
| Spatial block CV | 0.876 | 62.7% |
| Random CV | 0.922 | 72.8% |

**An inflation of 0.046 AUC.**

Adjacent stream-sediment samples drain adjacent catchments and share a geological setting. A random
split puts neighbours in the test set — it lets the model memorise and call it skill.

Almost all spatial data has this structure. A number produced with a random split is not evidence.

---

## Trap 3: hand-crafted geological ratios do very little for trees

I built 26 ratios that any geochemist would reach for: K/Rb for fractionation, Sr/Y for an adakitic
signature, Cu/Mo for porphyry zoning, Ba/Sr for alteration, plus Th/U, La/Yb and others.

| Features | AUC | Top-10% capture |
| --- | ---: | ---: |
| 60 elements | 0.876 | 62.7% |
| 60 elements + 26 ratios | 0.879 | 63.0% |

**+0.003.**

A gradient-boosted tree already learns the interaction of two features on its own. Ratios earn their
keep in *interpretation* and in *linear models* — not in tree scores.

If a paper claims geological ratios significantly improved a gradient-boosted model, check the seeds.

---

## Trap 4: strict labels cannot train, but must be reported

In the occurrence database, `Showing` accounts for about 70% of records. Many are a mineral stain on
an outcrop. Treating a producing mine and a stain as the same positive teaches the model where rocks
are, not where ore is.

I tried training on strict labels only (producer, past producer, developed prospect):

| Training labels | Evaluated on | AUC |
| --- | --- | ---: |
| Loose (all 1,813) | loose positives | 0.879 |
| Loose (all 1,813) | **strict deposits (195)** | **0.858** |
| Strict (195) | strict deposits | 0.695 |

The third row looks like "better labels broke the model". It did not. **117 positive samples is simply
not enough to train on.**

The second row is the point: **a model trained on loose labels still reaches 0.858 on actual deposits.**
It learned geology, not exploration history.

**Protocol: train loose, report strict.**

---

## Six deposit families: where the method works and where it does not

Same pipeline, different target:

| Family | Occurrences | AUC | Top-10% capture | Strict-subset AUC |
| --- | ---: | ---: | ---: | ---: |
| Porphyry Cu | 1,813 | **0.879** | 63.0% | 0.858 |
| Orogenic Au | 1,029 | 0.818 | 45.4% | **0.862** |
| VMS | 352 | 0.779 | 40.8% | 0.707 |
| Skarn | 612 | 0.766 | 41.9% | **0.834** |
| Epithermal Au-Ag | 421 | 0.761 | 44.3% | 0.746 |
| Magmatic Ni-Cu-PGE | 144 | **0.529** | 24.6% | 0.479 |

Two things stand out.

**First:** orogenic gold and skarn score *higher* on the strict deposits than on the loose labels
(0.862 vs 0.818; 0.834 vs 0.766). That is what a model finding ore rather than showings looks like.

**Second:** magmatic Ni-Cu fails at chance level.

---

## Why Ni-Cu fails: a scale mismatch, not a modelling problem

A porphyry copper system has an alteration halo kilometres across. Potassic, phyllic and propylitic
zones spread out far enough that a stream-sediment sample almost cannot avoid the anomaly.

A magmatic sulphide body is tens to hundreds of metres across. The survey samples one site per
14 km², and each sample integrates a catchment of several to tens of km². **The signal is diluted
before it ever reaches the sample.**

Signal-to-noise is worse still: these deposits sit in ultramafic rocks whose Ni and Cr background is
already extreme, so anomaly and background barely separate.

Same method. AUC 0.879 on porphyry, 0.529 on Ni-Cu. No amount of tuning closes that gap, because the
sampling resolution never had access to the information.

---

## How stable are these numbers

A reviewer will ask why 2 km and 10 km. Fair question.

**Block size:**

| Block | AUC | Top-10% capture |
| --- | ---: | ---: |
| 0.5° | 0.895 | 65.7% |
| 1.0° | 0.876 | 62.7% |
| 2.0° | 0.867 | 59.3% |
| 3.0° | 0.846 | 55.0% |

**Smaller blocks give higher AUC — that is leakage, not progress.** Smaller blocks put training and
test blocks closer together. The 0.5° number is inflated; 0.846 at 3° is the conservative floor.

**Distance thresholds:**

| Positives | Negatives | AUC | Top-10% capture |
| --- | --- | ---: | ---: |
| ≤2 km | ≥5 km | 0.824 | 50.3% |
| ≤2 km | ≥10 km | 0.876 | 62.7% |
| ≤2 km | ≥20 km | 0.916 | 71.7% |
| ≤5 km | ≥30 km | 0.925 | 49.9% |

Push the background farther away and the task gets easier, because most of the planet genuinely has
no deposit.

**So the honest interval is AUC 0.824–0.925 and capture 49–72%.**

Layer statistical uncertainty on top. A block bootstrap (1,000 resamples over spatial blocks) gives:

```
AUC      0.876   95% CI [0.847, 0.902]
top-10%  62.7%   95% CI [56.0%, 69.6%]
```

The random-split number (0.922) falls *outside* that interval, so the 0.046 inflation is real. The
3-degree block result (0.846) falls *inside* it, so block-size sensitivity is on the order of
statistical noise. My 2 km / 10 km choice sits in the
middle, which is defensible — but **any prospectivity paper that reports a single number should be
asked both questions.**

---

## I tried one more feature. It does not help either, and that is the point

Exploration geochemistry does not usually work with absolute concentrations. It works with anomalies
relative to a local background — the classic two-level framework of regional background plus local
anomaly.

So I computed, for every element and every sample, the log ratio against the median of its 50 nearest
neighbours:

| Features | AUC | Top-10% capture |
| --- | ---: | ---: |
| Absolute concentrations | 0.876 | 62.7% |
| Local anomalies only | 0.802 | 46.4% |
| Both | 0.887 | 64.6% |

Anomalies alone are *worse* by 0.074 — absolute concentrations carry regional-scale information
(which terrane, what background) that the anomaly discards.

The combination looks best. But:

```
absolute    95% CI [0.849, 0.902]
combined    95% CI [0.861, 0.911]
```

**The intervals overlap almost completely. The +0.011 is inside the noise.**

Add the earlier two: geological ratios +0.003, stratigraphy +0.005. **Three feature engineering
attempts, none of them significant.**

Meanwhile the random-split inflation (0.046) and the strict-label collapse (0.184) sit far outside
the intervals.

**So when you read "adding feature X significantly improved performance", ask for the confidence
interval first.**

## I found a leak in my own result

The evidence says task definition matters most, so I tried a task-definition change: **soft labels**.
Instead of discarding the 2-10 km buffer entirely, weight those samples by exp(-d/3) and let them
train the model.

First run:

| Scheme | AUC | Top-10% capture |
| --- | ---: | ---: |
| Hard labels (buffer discarded) | 0.884 | 63.6% |
| Soft labels | **0.927** | **73.4%** |

**+0.043 AUC and +9.7 percentage points** — larger than every feature-engineering attempt combined.

Then I asked why the gain was so large, and found the problem was mine: the extra training samples in
the 2-10 km buffer were **not excluded from the test folds' spatial blocks**. They sit right next to
the test positives, so the model was being handed the answer.

After the fix:

| Scheme | AUC | Top-10% capture |
| --- | ---: | ---: |
| Hard labels | 0.884 | 63.6% |
| Soft labels (blocks excluded) | 0.897 | 67.4% |

**+0.043 became +0.013, back inside the noise.**

A single methodological slip inflated the result by a factor of 3.3. It raised no error and gave no
warning — it just made the number look better.

**Every spatial prediction paper should be asked one question: are your training samples in the same
spatial block as the locations you are predicting?**

## Ranked by effect size

| Intervention | AUC change |
| --- | ---: |
| Loose vs strict training labels (117 positives) | **-0.184** |
| Cross-region vs in-region | -0.11 to -0.055 |
| Distance thresholds (negatives 5 km vs 20 km) | -0.092 |
| Block size (0.5° vs 3°) | -0.049 |
| Cross-validation: spatial vs random | **+0.046** |
| Geology features (stratigraphy) | +0.005 |
| Model choice (GBDT vs logistic regression) | -0.008 |
| Detection-limit handling (trees) | -0.001 |

Two cross-checks support this ordering. Training on the southern half of the province and predicting
the north gives AUC 0.821; the reverse gives 0.766 — above chance across 1,000 km, but well below the
in-region 0.876. And a plain logistic regression matches the gradient-boosted tree (0.868 vs 0.876),
so the signal lives in the data and the evaluation, not in the algorithm.

**How you define and validate the task matters an order of magnitude more than what you add or which
model you use.** That is true well beyond geology.

---

## The most honest number in this project

Every AUC above has an unstated caveat: the model has, to some degree, seen data near the deposits.
Spatial block CV removes the same block, but samples around a deposit can still reach training through
neighbouring blocks.

A genuine prospective test should hide the target deposits entirely.

So I removed **everything within 25 km of all 195 real deposits** (producers, past producers, developed
prospects), trained on what was left, and asked the model to find them.

| Metric | Value |
| --- | ---: |
| Holdout AUC | 0.856 |
| Median percentile of real-deposit samples | **15.5%** |

| Fraction of province selected | Real deposits covered | Lift over random |
| --- | ---: | ---: |
| 5% | 19.7% | 3.9x |
| **10%** | **34.2%** | **3.4x** |
| 20% | 59.0% | 3.0x |

Compare:

| Evaluation | Top-10% capture | Lift |
| --- | ---: | ---: |
| In-region spatial CV | 62.7% | **6.3x** |
| **True holdout (deposits unseen)** | **34.2%** | **3.4x** |

**Spatial cross-validation overstates prospective skill by roughly a factor of two.**

The earlier number is not wrong — it measures how well this data can be fitted. But the only number
that answers "would this help me find a new deposit" is 3.4x.

Reporting 6.3x without 3.4x misleads the reader.

## The last trap: a stream sediment is not a point

Every label above rests on a crude assumption: a sample within 2 km of a deposit counts as positive.
But a stream sediment sample integrates its upstream catchment, not a circle.

I downloaded HydroRIVERS (117,847 reaches in the BC window), matched every sample to its nearest
reach, and propagated downstream from each occurrence:

```
samples within 2 km of a deposit      1,397
  whose reach actually drains it      1,141  (81.7%)
  whose reach does not                  256  (18.3%)  <- false positives
```

**The distance rule is wrong on 18% of positives.** Those 256 samples sit next to a deposit on the map,
but the water does not flow from it.

Switching to "downstream and within 5 km":

| Label | Positives | AUC | Top-10% capture |
| --- | ---: | ---: | ---: |
| Within 2 km | 1,397 | 0.881 | 61.8% |
| **Downstream and <=5 km** | 3,370 | **0.888** | 56.7% |

Cross-validation improves and there are 2.4x more positives. **But the true holdout barely moves:
3.4x to 3.2x.**

Those 256 mislabelled samples were never driving the score. The model is reading regional-scale
geochemical structure, not whether one sample happens to drain one deposit.

**Say clearly how you defined positives. But do not expect a better definition to buy you prospective
skill.**

## What I did not solve

**Cross-survey comparability was checked only crudely.** I compared per-element medians and dropped
the elements that disagree. I did not use reference materials, align detection limits, or model the
non-linear effects of different digestions.

**There is no quantitative model linking deposit size to sampling resolution.** I can say that a
magmatic sulphide body tens of metres across cannot be seen by a survey at one site per 14 km², but I
cannot give the formula that says which deposit sizes this sampling density can detect. That formula
would be the genuinely useful thing.

---

## Reproduce

All code is in the repository. CPU only, about six minutes end to end.

| Quantity | Value |
| --- | --- |
| Porphyry Cu AUC (spatial block CV) | 0.876 |
| Top-10% capture | 62.7% |
| Strict-deposit subset AUC | 0.858 |
| Inflation from random splits | +0.046 |
| Gain from hand-crafted ratios | +0.003 |

---

*Data: BC Geological Survey, DataBC, USGS. Method: HistGradientBoosting with 1° x 1° spatial block
cross-validation.*
