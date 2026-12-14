# Three inflations in spatial machine learning, measured on three public spatial tasks

*Draft manuscript. All numbers regenerate from https://github.com/beici-dev/bc-prospectivity*

---

## Abstract

Cross-validation with randomly drawn folds is the default way to report the skill of a spatial classifier, and on autocorrelated data it overstates that skill. We measure three such inflations on three unrelated public tasks: porphyry-Cu prospectivity from 65,008 stream-sediment samples in British Columbia, forest cover from 581,012 UCI Covertype points, and house value from 20,640 California census tracts. Replacing a random split with 1-degree spatial blocks moves AUC from 0.922 to 0.876 on the geochemical data and from 0.940 to 0.899 on Covertype, a gap that resamples to +0.0413 with a 95% interval of [+0.0346, +0.0484]. Blocked validation is itself optimistic: withholding every sample within 25 km of all 195 known deposits drops top-10% capture from 62.7% to 34.2% and apparent lift from 6.3x to 3.4x.

Two results cut against the standard advice. Whether the predictors can locate a sample tracks the inflation, 22.6 times better than chance on the geochemical data against 3.8 times on California, though two direct manipulations moved the inflation the other way, so it is a correlate rather than a demonstrated cause. And the spatial-CV score is a family of numbers: on Covertype it runs from 0.007 to 0.111 with only the block size changed. Across six deposit families the method is scale dependent, from 0.876 for porphyry Cu to 0.619 for magmatic Ni-Cu.

## 1. Introduction

A mineral prospectivity map assigns a probability to each location. Its quality is usually summarised
by AUC, and that number is usually computed by cross-validation. Two things follow, and neither is
often stated: the number depends on how the folds were drawn, and it depends on whether the model has
seen anything like the places it is being asked about.

The methodological literature on prospectivity mapping has grown quickly. Recent work addresses interpretable deep models [2, 3], semi-supervised and ensemble approaches [6], label representativeness [4], extreme class imbalance [5], uncertainty quantification [7, 8] and the geological reliability of deep models [17]. Weights of Evidence remains the classical baseline and is still being extended [13-15, 18], while machine learning for prospectivity has a decade of precedent [26, 27].

Evaluation itself has only recently come under the same scrutiny. Santibañez-Leal (2026) [1] builds an interactive tool that makes
two inflations first-class: evaluation inflation (random versus spatial cross-validation, WoE 0.72 to
0.64 on the US Midcontinent MVT belt) and modelling inflation (Weights of Evidence assumes conditional
independence, and its contrasts fail their own error bars there). We take that framing as the starting
point and ask three further questions:

1. Is spatial cross-validation the honest number, or is it still optimistic, and does the answer depend on the field?
2. Why exactly does Weights of Evidence underperform a learned classifier? Is it the conditional
   independence assumption, as commonly assumed, or something else?
3. Does the answer transfer across deposit types and across national borders, and if not, why not?

We answer on a single, fully public dataset covering an entire jurisdiction, which allows the same
protocol to be applied to many deposit types without any change other than the label definition.

---

## 2. Data

| Dataset | Source | Size |
| --- | --- | --- |
| Regional Geochemical Survey | BCGS GeoFile 2020-08 | 65,008 samples, 133 analytical columns, 72 elements |
| MINFILE | DataBC | 15,142 deposits and prospects, genetically classified |
| USGS National Geochemical Survey | USGS OFR 2004-1001 | 74,408 sites, 44 ICP40 elements |
| USGS MRDS | mrdata.usgs.gov | 266,599 US records, 433 porphyry-Cu occurrences |
| HydroRIVERS v1.0 | hydrosheds.org | 117,847 river reaches within the BC window |

Samples are 51,299 stream sediments, 9,180 lake sediments, 4,491 moss and 38 springs; stream and lake
sediments are used. Coverage is one site per roughly 14 km² over more than 80% of the province.

**Detection limits.** A negative analytical value means below detection limit and its absolute value is
that limit; a negative longitude means west. Handling is discussed in §4.4.

**Analytical heterogeneity.** The same element is measured by two to four methods (Ag by ICP, INAA, AAS
and fire assay). We keep one method per element — the one that detects the most samples — because the
alternative, a wide matrix in which the same element appears four times with four detection limits,
is mostly missingness.

---

## 3. Methods

### 3.1 Labels

A sample is positive if it lies within 2 km of an occurrence of the target family, negative if beyond
10 km, and discarded in between. For porphyry Cu (L01–L04) this leaves 48,980 samples with 1,397
positives (2.85%) in 115 blocks of 1° × 1°.

A second label definition uses the drainage network: a sample is positive if the river reach it sits
on drains an occurrence, and is within 5 km of it. This uses 3,370 positives.

### 3.2 Features

Sixty elements, log-transformed after detection-limit imputation. Where a family is compared across
surveys, only the twelve elements whose per-element median ratio between the two surveys falls within
a factor of two are used (§4.7).

### 3.3 Model

`HistGradientBoostingClassifier`, class-balanced, fixed seed, 250 iterations. We compare against a random
forest (AUC 0.877) and logistic regression (0.868) on identical folds and find the choice immaterial.

### 3.4 Validation

Spatial cross-validation is increasingly preferred to random splits, both in geoscience and in adjacent fields [9-12, 25]. Five-fold grouped cross-validation on 1° blocks is used here. The block size is not chosen by eye: the correlogram
(§4.2) places the autocorrelation range near 100 km.

For the holdout test, all samples within 25 km of the 195 real deposits (producers, past producers and
developed prospects) are removed before training.

### 3.5 Metrics

AUC, and capture rate — the share of known occurrences inside the highest-scoring X% of the area.
Accuracy is uninformative at a 2.85% positive rate. Confidence intervals come from resampling spatial
blocks, not samples.

The estimand is the AUC of a random pair — a sample within 2 km of a porphyry-Cu occurrence against a
sample at least 10 km from any occurrence — under a stated validation scheme. It measures ranking
separation on this sampled region, not the probability that a site hosts a deposit. Every comparison
below holds the pair construction fixed and changes only the scheme, which is why the differences are
interpretable even though the absolute AUC is conditional on the label definitions of §3.1.

---

## 4. Results

### 4.1 Baseline

| | AUC | 95% CI | Top-10% capture |
| --- | ---: | --- | ---: |
| Spatial block CV | 0.876 | [0.847, 0.902] | 62.7% |
| Random CV | 0.922 | — | 72.8% |

### 4.2 Evaluation inflation, and how to size the blocks

Moran's I of the binary target is **0.680** (p = 0.001, KNN k = 8). The correlogram:

| Band | Moran's I |
| ---: | ---: |
| 10 km | +0.666 |
| 25 km | +0.347 |
| 50 km | +0.140 |
| 75 km | +0.088 |
| 100 km | +0.054 |
| 300 km | +0.010 |

It does not cross zero within 300 km. It falls below 0.05 near 100 km, which is why 1° (111 km) is the
minimum defensible block and 3° is conservative.

A counterintuitive corollary: **residual autocorrelation is not a validity check.** Random CV leaves
*whiter* residuals (Moran's I +0.473) than spatial CV (+0.510), because under a random split the model
absorbs the spatial signal into its predictions. Low residual autocorrelation can be a symptom of
leakage.

### 4.3 Holdout inflation

Withholding everything within 25 km of all 195 real deposits:

| Evaluation | Top-10% capture | Lift over random |
| --- | ---: | ---: |
| In-region spatial CV | 62.7% | **6.3x** |
| True holdout | **34.2%** | **3.4x** |

The median percentile of the withheld deposit samples is 15.4% — a typical real deposit lands in the
top sixth of the province, having never been seen. The model transfers, at roughly half the apparent
skill.

**This inflation is larger than the evaluation inflation.** The gap between random and spatial CV is
0.046 AUC; the gap between spatial CV and a real holdout is a factor of two in capture rate.

### 4.4 Detection limits are model-dependent

| Model | Handled | Raw negatives |
| --- | ---: | ---: |
| Gradient-boosted trees | 0.876 | 0.877 |
| Logistic regression | 0.868 | 0.837 |

Trees are invariant: they see only rank, and swapping one constant for another moves no split point.
Linear models lose 0.031. The widely repeated warning is true for linear models, neural networks and
anything distance-based, and false for tree ensembles. What is universal is that `log(-1)` is NaN, and
pandas will drop those rows silently.

### 4.5 How many positives are needed

| Positives | AUC |
| ---: | ---: |
| 60 | 0.606 |
| 120 | 0.724 |
| 240 | 0.801 |
| 480 | 0.858 |
| 900 | 0.868 |
| 1,397 | 0.876 |

The knee is near 480. Training on the 195 strict deposits (117 positive samples) gives 0.674, which
sits between the 60- and 120-positive points on this curve — the strict-label result is a sample-size
effect, not a label-quality effect. Training on loose labels and evaluating on strict deposits gives 0.858.

### 4.6 Feature engineering does not move the number

| Attempt | AUC change | Outside noise (±0.03)? |
| --- | ---: | --- |
| 26 geological log-ratios | +0.003 | no |
| Stratigraphy, 144 groups | +0.001 | no |
| Local-background anomalies | +0.011 | no |
| Soft distance-decay labels | +0.013 | no |
| Stratigraphy, 698 units | **−0.016** | no |

Each row is compared against its own baseline under that configuration (label definition and feature
set differ between rows), so magnitudes are comparable but not directly summable.

Alternative anomaly-delineation families — fractal concentration-area [21], manifold learning [20] and interpretable tree models [19] — were not tested here and may behave differently.

The granularity result is instructive. With 814 stratigraphic units and a median of 12 samples per
unit, 46% of units have fewer than ten samples and target encoding compresses them to the prior. Only
169 units (83% of samples) carry enough data. **Match categorical granularity to samples per class;
about 50 is a reasonable floor.**

### 4.7 Deposit type determines how much of the map is usable

Six families, identical features, folds and model. Because the label definition is itself a degree of
freedom, both are reported: positives by distance alone, and positives restricted to samples whose
drainage actually reaches the occurrence. Intervals resample spatial blocks, not samples.

**Definition A: within 2 km, no drainage requirement**

| Family | Positives | AUC | 95% CI | PR-AUC | P@10% | Base |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| Porphyry Cu | 1,397 | 0.876 | [0.851, 0.900] | 0.290 | 17.9% | 2.9% |
| Orogenic Au | 738 | 0.818 | [0.769, 0.857] | 0.075 | 6.5% | 1.4% |
| VMS | 333 | 0.785 | [0.730, 0.827] | 0.024 | 2.2% | 0.6% |
| Epithermal Au-Ag | 332 | 0.770 | [0.688, 0.830] | 0.065 | 2.6% | 0.6% |
| Skarn | 339 | 0.756 | [0.685, 0.805] | 0.032 | 2.4% | 0.6% |
| Magmatic Ni-Cu-PGE | 118 | 0.619 | [0.522, 0.749] | 0.006 | 0.5% | 0.2% |

**Definition B: within 2 km and draining the occurrence**

| Family | Positives | AUC | 95% CI |
| --- | ---: | ---: | --- |
| Porphyry Cu | 1,141 | 0.867 | [0.838, 0.895] |
| Epithermal Au-Ag | 123 | 0.789 | [0.643, 0.860] |
| Orogenic Au | 206 | 0.768 | [0.702, 0.830] |
| Magmatic Ni-Cu-PGE | 60 | 0.739 | [0.584, 0.824] |
| Skarn | 120 | 0.698 | [0.603, 0.761] |
| VMS | 77 | 0.569 | [0.423, 0.762] |

**Two things the intervals force us to say.**

First, only one conclusion survives both definitions: **porphyry Cu is the best-served family.** The other
five reorder between definitions, and under Definition A the intervals of VMS [0.730, 0.827], epithermal
[0.688, 0.830] and skarn [0.685, 0.805] overlap almost completely. **A ranking of those five is not
supported by these data.** Statements of the form "method X works for deposit type Y better than Z", which
are common in this literature, need intervals of this kind before they mean anything.

Second, AUC understates how much the families differ, because the positive rate differs. Reported as
precision against the base rate, porphyry reaches a tenfold enrichment (0.290 against 0.029), orogenic gold
fivefold, VMS fourfold and magmatic Ni-Cu threefold. **Every family carries signal; they differ in how
much.** Framing Ni-Cu as a failure was wrong: at 0.619 with a 3x enrichment it is weak, not absent.

The mechanism is still what the scale argument predicts - a porphyry system has an alteration halo
kilometres across, a magmatic sulphide body tens to hundreds of metres, and one sample integrates a
catchment of several to tens of km2 - but the data support "less signal", not "no signal".

### 4.8 Spatial transfer within the province

| Evaluation | AUC | Top-10% capture |
| --- | ---: | ---: |
| Random 70/30 | 0.924 | 71.8% |
| Spatial CV | 0.876 | 62.7% |
| South to north | 0.821 | 45.1% |
| Hold out SE quadrant | 0.819 | 47.6% |
| West to east | 0.812 | 47.4% |
| Hold out NW quadrant | 0.793 | 40.9% |
| North to south | 0.766 | 37.0% |
| East to west | 0.749 | 33.9% |
| Hold out SW quadrant | **0.695** | 27.2% |

Each additional layer of honesty costs performance. Difficulty is ordered by geological similarity and
deposit density, not by distance.

### 4.9 Crossing a border: harmonisation is not deposit-type neutral

BC to the United States, using the twelve elements on which the two surveys agree:

| Family | BC AUC | US AUC | Cross-country |
| --- | ---: | ---: | ---: |
| Porphyry Cu | 0.855 | — | **0.796** |
| Epithermal Au-Ag | 0.701 | — | 0.625 |
| Skarn | 0.672 | — | 0.613 |
| VMS | 0.471 | — | 0.509 |

But restricting to comparable elements costs different amounts for different families:

| Family | 12 harmonised | All 60 | Cost |
| --- | ---: | ---: | ---: |
| **Epithermal** | **0.671** | **0.789** | **−0.118** |
| VMS | 0.542 | 0.569 | −0.027 |
| Porphyry Cu | 0.844 | 0.867 | −0.023 |

Epithermal systems are found through Au-Ag-As-Sb-Hg-Se-Te-Ba; almost none survive the filter. A
transferability ranking computed on one shared feature set silently penalises the families whose
pathfinders were discarded.

### 4.10 What actually fixes cross-border transfer

Two candidate fixes were tested on the same labels and folds.

**Quantile mapping does not work.** Mapping each US element onto the BC distribution by its own
percentile removes the scale difference by construction, so every element becomes usable:

| Family | 12 comparable elements | Quantile-mapped, 44 elements |
| --- | ---: | ---: |
| Porphyry Cu | 0.796 | **0.719** |

Porphyry Cu got worse, from 0.796 to 0.719. The reason is instructive: the model learns absolute thresholds
("Cu above 120 ppm"), and quantile mapping converts them into rank thresholds ("Cu in the local top
5%"). The top 5% of US copper is not where US porphyries are, because the two regions have different
backgrounds. Absolute thresholds transfer better than rank thresholds when the regional distributions
genuinely differ.

**A small number of local labels does work.** Adding a fraction of the US labels to the BC training
set, with the evaluation always on US spatial blocks that never entered training:

| Family | BC only | +10% US labels | +25% | +50% |
| --- | ---: | ---: | ---: | ---: |
| Porphyry Cu | 0.790 | 0.645 | 0.758 | **0.791** |
| Epithermal Au-Ag | 0.620 | **0.775** | 0.714 | 0.727 |
| Skarn | 0.598 | **0.780** | 0.799 | 0.786 |

Epithermal gains 0.155 and skarn 0.182 from a tenth of the local labels. Porphyry dips at 10% because
it already transfers well (0.790) and a small, upweighted local sample mostly adds variance; by 50% it
returns to 0.791.

**The bottleneck for cross-border transfer is label availability, not feature harmonisation.** Effort
spent curating comparable elements buys less than a field campaign that assays a few dozen local
samples.

### 4.11 Weights of Evidence: the deficit is not collinearity

| Method | Random CV | Spatial CV | Inflation |
| --- | ---: | ---: | ---: |
| WoE, this study | 0.702 | 0.659 | +0.043 |
| GBDT, this study | 0.943 | 0.888 | +0.055 |
| WoE, Santibañez-Leal (2026) | 0.72 | 0.64 | +0.087 |
| MLP, Santibañez-Leal (2026) | 0.98 | 0.95 | +0.030 |

Two independent studies, different deposit types, different countries. The US case uses the open Midcontinent dataset of [22]. Absolute AUCs land within
0.02–0.06 of each other, and the learned-versus-WoE advantage is +0.229 here against +0.214 there.

The deficit is usually attributed to violated conditional independence. We tested the mechanism by
changing only the collinearity, from 60 element layers to 8 curated, geologically motivated ones:

| Layers | WoE AUC | GBDT AUC |
| --- | ---: | ---: |
| 60 | 0.659 | 0.888 |
| 8 curated | **0.643** | 0.780 |

**Reducing redundancy made WoE slightly worse.** Weights of Evidence [23] remains actively developed, with stratified Monte Carlo sampling of weights [13], data-driven logistic weighting of evidence layers [14], three-dimensional applications [15], spatially constrained architectures [16] and fuzzy variants [18]. Formal conditional-independence testing in the Agterberg-Cheng sense [24] was not attempted here; our test changes the collinearity directly.

The candidate explanation that survives is the
functional form: WoE is additive in log-odds and cannot represent interactions, and equal-frequency
binning flattens the extreme values that matter. Collinearity is one mechanism producing untrustworthy
weights; it is not the only one, and here it is not the operative one.

### 4.12 An operational statement

Conformal prediction (LAC), calibrated inside spatial folds, α = 0.10:

| Metric | Value |
| --- | ---: |
| Empirical coverage (nominal 90%) | **91.0%** |
| Positive-class set covers | 16.9% of the area |
| Recall on known deposits | 68.1% |
| Precision of that set | 31.2% |
| Background rate | 7.75% |

Conformal calibration has recently been combined with positive-unlabelled learning for prospectivity mapping [8]. Explore 17% of the province and roughly one site in three is near a known deposit, with a stated
coverage guarantee. The guarantee is marginal, not conditional, and conformal methods assume
exchangeability between calibration and test data — which spatial blocking deliberately breaks. The
marginal guarantee survived (91.0% against 90%); conditional coverage did not and cannot be assumed.

### 4.13 The same three inflations in an unrelated domain

A claim about evaluation practice is only useful if it generalises beyond the field where it was found.
The identical protocol was therefore run on UCI Covertype: 581,012 forest survey points, 50 topographic
and soil predictors, target = Spruce/Fir against all other cover types (36.5% positive). This is a
standard machine-learning benchmark, not a geoscience dataset, and it shares only one property with the
prospectivity task: observations that are close together are not independent.

Row order in Covertype is spatially continuous - elevation correlates 0.98 at lag 1 and 0.33 at lag 100 -
so 5,000-row contiguous blocks serve as spatial blocks, giving 117 of them.

| Inflations | Prospectivity (BC) | Covertype |
| --- | ---: | ---: |
| Random CV | 0.922 | 0.940 |
| Spatial block CV | 0.876 | 0.899 |
| **Evaluation inflation** | **+0.046** | **+0.041** |

The Covertype gap resamples to +0.0413 with a 95% interval of [+0.0346, +0.0484], positive in all 300
block-bootstrap replicates. **Two unrelated domains, two unrelated feature sets, and the same inflation
of four to five points.** This is not a property of geochemistry; it is a property of evaluating any
spatially autocorrelated classifier with random folds.

The second inflation also reproduces, and is larger. Training on one wilderness area and testing on
another:

| Train | Test | Test positives | AUC | PR-AUC | Base rate |
| --- | --- | ---: | ---: | ---: | ---: |
| Wild 1 | Wild 3 | 87,528 | 0.793 | 0.609 | 0.346 |
| Wild 3 | Wild 1 | 105,717 | 0.682 | 0.566 | 0.405 |
| Wild 3 | Wild 2 | 18,595 | 0.562 | 0.682 | 0.622 |
| Wild 1 | Wild 2 | 18,595 | **0.399** | **0.550** | 0.622 |

One transfer lands **below chance (0.399)** and below the base rate on precision (0.550 against 0.622) -
the model would have done better predicting the regional average. Blocked cross-validation reported 0.899
for this same task.

The third inflation behaves the same way. Removing three hillshade features changes AUC by +0.0003;
dropping forty soil-type features, the largest single block of predictors, costs 0.147. Feature choice
matters less than the evaluation design, and removing a third of the columns can be free.

The mechanism is identical in both domains: spatial autocorrelation means a random split places nearly
identical observations on both sides of the fence, and the model is credited with skill it does not have
on unseen ground.

### 4.14 The mechanism, tested on a third dataset by removing two features

A cleaner test is available in California housing: 20,640 census tracts, target above the 80th
percentile of median house value (20.0% positive), six socio-economic predictors, and latitude and
longitude available as two extra columns. Everything else is fixed; the only difference between the
two halves of the table is whether the model is allowed to see where a sample is.

| Block size | Blocks | Without coordinates | With coordinates | Inflation without | Inflation with |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.25° | 518 | 0.9228 | 0.9396 | +0.0049 | +0.0280 |
| 0.50° | 176 | 0.9223 | 0.9304 | +0.0053 | +0.0371 |
| 1.00° | 55 | 0.9231 | 0.9266 | +0.0045 | +0.0410 |

Without coordinates the inflation is 0.005 — effectively nothing, and it does not grow with block
size. With coordinates the inflation is 0.028 to 0.041, the same range as British Columbia and
Covertype. The predictors' autocorrelation is not what inflates the score; their ability to say
where a sample is, is. The block-size dependence appears only in the coordinate-included column.

### 4.15 Spatial cross-validation is a family of numbers, not a number

Every result above that reports a "spatial CV" score implicitly reports one point on a curve. Changing
only the block size, with the same data, features and model, moves both the score and the measured
inflation:

**British Columbia, porphyry Cu** (random CV fixed at 0.922)

| Block | Blocks | Spatial CV AUC | Inflation |
| ---: | ---: | ---: | ---: |
| 0.5° | 418 | 0.895 | +0.027 |
| 1.0° | 115 | 0.876 | +0.046 |
| 2.0° | 38 | 0.867 | +0.055 |
| 3.0° | 20 | 0.846 | +0.076 |

**Covertype** (random CV fixed at 0.940)

| Block | Blocks | Spatial CV AUC | Inflation |
| ---: | ---: | ---: | ---: |
| 1,000 rows | 582 | 0.933 | +0.007 |
| 2,000 | 291 | 0.924 | +0.016 |
| 5,000 | 117 | 0.898 | +0.041 |
| 10,000 | 59 | 0.879 | +0.061 |
| 20,000 | 30 | 0.856 | +0.084 |
| 50,000 | 12 | 0.829 | +0.111 |

The inflation is a **monotone function of the block size**, and the range is large: 0.027 to 0.076 in
British Columbia, 0.007 to 0.111 on Covertype - a factor of sixteen. Small blocks still leak; the
estimate converges downward as blocks grow, until there are too few blocks left to estimate anything.

Roberts et al. (2017) established that blocked estimates depend on how blocks are defined. The
contribution here is not that dependence but its size on three public tasks, and the fact that it is a
monotone curve rather than a nuisance parameter to be averaged over.

**This is the most consequential finding in this paper, and it cuts against the usual advice.** "Report
spatial cross-validation" is not a well-defined instruction. Reported without the block size and the
reason for it, a spatial CV score is an arbitrary point on this curve, and two papers using the same
data and model can differ by up to 0.05 AUC in British Columbia and 0.10 on Covertype on that choice
alone.

The discipline that follows is the one used here: derive the block size from the measured
autocorrelation range (the correlogram of §4.2), report the curve rather than a point, and say which
point is being quoted.

### 4.16 Catchment labels

Using HydroRIVERS, matching every sample to its nearest reach and propagating downstream:

```
samples within 2 km of a deposit      1,397
  whose reach drains it               1,141  (81.7%)
  whose reach does not                  256  (18.3%)
```

The distance rule is wrong on 18% of positives. On a common evaluation set, the catchment label is
slightly better (AUC 0.892 against 0.883) and uses 2.4x more positives — but the true holdout barely
moves (3.4x to 3.2x). The mislabelled samples were never driving the score.

---

## 5. Discussion

Three things follow.

**The evaluation choice dominates the feature choice, by an order of magnitude.** Task definition
(−0.205), distance thresholds (−0.092), transfer regime (−0.11 to −0.055), block size (−0.049) and
split scheme (+0.046) all exceed every feature-engineering result (+0.013 at best, −0.016 at worst) and
the model choice (−0.008). If effort is finite, it belongs in how the task is defined and validated.

**Spatial cross-validation is necessary but not sufficient.** It removes the leakage that random splits
introduce, and it is the number Santibañez-Leal calls honest. But a holdout that withholds the deposits
themselves halves the apparent skill again. A prospectivity paper reporting spatial CV alone is still
overstating what the map can do.

**Transferability is a property of the deposit type, but it is a floor, not a ceiling.** Porphyry Cu
crosses a border at 0.796 with no local data; epithermal and skarn reach only 0.62 and 0.60. That
ranking is real. What is not fixed is the level: a tenth of the local labels lifts epithermal to 0.775
and skarn to 0.780, so the limiting factor is how many local assays exist, not how the elements were
harmonised. Deposits whose footprint is small relative to sampling resolution remain hard - magmatic
Ni-Cu is the weakest family at 0.619 even in-province - and the learning curve says that is a
data-density limit rather than a modelling one.

---

## 6. Limitations

1. The catchment label uses the nearest reach rather than a full flow-accumulation model, and lake
   sediments (9,180 samples) are pooled with stream sediments despite more diffuse catchments.
2. Block cross-validation removes autocorrelation leakage but not the pooling bias that spatial
   leave-pair-out cross-validation corrects. The latter is a better estimator and was not implemented.
3. The WoE baseline is a plain implementation (equal-frequency bins, Laplace smoothing). Fuzzy or
   regularised variants would score higher, shrinking the reported margin.
4. Cross-survey comparability was assessed only by per-element median ratios. No reference materials,
   no detection-limit alignment, no model of digestion effects.
5. There is no quantitative model linking deposit size to sampling resolution. The Ni-Cu failure is
   explained qualitatively; a detection-probability curve would be more useful.
6. Only 115 blocks at 1°; within-block correlation remains.
7. Negatives are samples at least 10 km from a known occurrence, not confirmed absences. The design is
   case-control, so AUC measures separation from unlabeled background; under positive-unlabeled
   sampling its absolute value is biased upward by an amount that depends on the unknown prevalence.
   The comparisons here apply every protocol to the same negatives, so the differences remain
   interpretable even when the absolute AUC does not.

---

## 7. Conclusion

On a fully public dataset covering an entire jurisdiction, the number that a prospectivity map is
usually judged by is inflated three times over. Random cross-validation is the best-known and the
smallest of the three. Withholding the deposits themselves costs more. And almost everything an
analyst might add to the model — ratios, geology, anomalies, better labels — changes the score by less
than the noise.

What survives is narrower and more useful: a map with a stated coverage guarantee that finds roughly
one known deposit per three sites checked in the top 17% of the area, applied only to deposit types
whose footprint the sampling density can actually resolve.

---

## Data and code availability

Data: BC Geological Survey GeoFile 2020-08; DataBC MINFILE; USGS OFR 2004-1001; USGS MRDS; HydroRIVERS
v1.0. Code, figures and every number in this manuscript: https://github.com/beici-dev/bc-prospectivity
(MIT). CPU only, roughly six minutes end to end; a GitHub Actions workflow re-runs the pipeline on every
push and fails if the headline AUC drops below 0.85. The standard open-source implementation of this workflow, eis_toolkit [28], is audited in the repository.

## References

1. Santibanez-Leal, F. (2026). ProspectMap: the two ways a mineral prospectivity map lies, quantified on the real US Mississippi-Valley-type belt. Zenodo. https://doi.org/10.5281/zenodo.21519008
2. Dong, Y.-L., et al. (2024). Deep Forest Modeling: an interpretable deep learning method for mineral prospectivity mapping. Journal of Geophysical Research: Machine Learning and Computation, 1, e2024JH000311. https://doi.org/10.1029/2024jh000311
3. Li, Q., et al. (2024). Mineral prospectivity mapping using semi-supervised machine learning. Mathematical Geosciences, 57, 275-305. https://doi.org/10.1007/s11004-024-10161-6
4. Parsa, M., et al. (2025). Class label representativeness in machine learning-based mineral prospectivity mapping. Natural Resources Research, 34, 1901-1925. https://doi.org/10.1007/s11053-025-10468-z
5. Nidhi, D., et al. (2026). Mineral prospectivity mapping under extreme imbalance using contrastive embeddings balanced learning. Discover Computing, 29. https://doi.org/10.1007/s10791-026-10192-z
6. Amirajlo, P., et al. (2026). Ensemble machine learning strategies for mineral prospectivity mapping under data scarcity. Scientific Reports, 16. https://doi.org/10.1038/s41598-026-40125-1
7. Wang, Z. (2026). Uncertainty quantification of deep learning algorithms for mineral prospectivity mapping. Geoscientific Model Development, 19, 8755-8777. https://doi.org/10.5194/gmd-19-8755-2026
8. Ahn, S., et al. (2026). Uncertainty-aware mineral prospectivity mapping with positive-unlabeled learning and conformal calibration. Natural Resources Research. https://doi.org/10.1007/s11053-026-10778-w
9. Radocaj, D., et al. (2025). A comparative assessment of regular and spatial cross-validation in subfield machine learning predictions. Eng, 6(10), 270. https://doi.org/10.3390/eng6100270
10. Aguilar-Ruiz, J. S., et al. (2026). Irredundant k-fold cross-validation for reliable, scalable and energy-efficient model evaluation. Machine Learning with Applications, 25, 101001. https://doi.org/10.1016/j.mlwa.2026.101001
11. Mekonnen, E., et al. (2026). Enhancing machine learning-based gully erosion susceptibility modeling using a prediction-oriented spatial cross-validation scheme. Environmental Challenges, 22, 101418. https://doi.org/10.1016/j.envc.2026.101418
12. Chand, R., et al. (2026). Explainable machine learning for climate change attribution and hotspot identification with spatial cross-validation. Scientific Reports, 16. https://doi.org/10.1038/s41598-026-57382-9
13. Luo, Y., et al. (2026). Stratified Monte Carlo sampled weights-of-evidence for gold prospectivity mapping in the Yilgarn Craton. Minerals, 16, 629. https://doi.org/10.3390/min16060629
14. Sabbaghi, H., et al. (2023). Data-driven logistic function for weighting of geophysical evidence layers in mineral prospectivity mapping. Journal of Applied Geophysics, 212, 104986. https://doi.org/10.1016/j.jappgeo.2023.104986
15. Xiao, F., et al. (2025). Three-dimensional prospectivity modeling of the Jinshan Ag-Au deposit, southern China, by weights-of-evidence. Journal of Earth Science, 36, 2038-2057. https://doi.org/10.1007/s12583-023-1822-6
16. Chen, Y., et al. (2026). Spatially constrained mineral prospectivity modeling with a programmable photonic deep extreme learning machine. Ore Geology Reviews, 199, 107671. https://doi.org/10.1016/j.oregeorev.2026.107671
17. Mohamed, T., et al. (2026). Geological reliability in deep learning mineral prospectivity mapping: a review. Minerals, 16, 1066. https://doi.org/10.3390/min16101066
18. Yousefi, M., & Carranza, E. J. M. (2015). Fuzzification of continuous-value spatial evidence for mineral prospectivity mapping. Computers & Geosciences, 74, 97-109.
19. Zhang, S., et al. (2024). Interpretable machine learning for geochemical anomaly delineation in the Yuanbo Nang district. Minerals, 14, 500. https://doi.org/10.3390/min14050500
20. Zhang, Q., et al. (2024). Manifold learning-based UMAP method for geochemical anomaly identification. Geochemistry, 84, 126157. https://doi.org/10.1016/j.chemer.2024.126157
21. Farhadi, S., et al. (2022). Combination of machine learning algorithms with the concentration-area fractal method for soil geochemical anomaly delineation. Minerals, 12, 689. https://doi.org/10.3390/min12060689
22. Lawley, C. J. M., et al. (2022). Geochemical and mineralogical data for the US Midcontinent. Ore Geology Reviews. https://doi.org/10.1016/j.oregeorev.2021.104635
23. Bonham-Carter, G. F. (1994). Geographic Information Systems for Geoscientists: Modelling with GIS. Pergamon.
24. Agterberg, F. P., & Cheng, Q. (2002). Conditional independence test for weights-of-evidence modeling. Natural Resources Research, 11, 249-255.
25. Roberts, D. R., et al. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical or phylogenetic structure. Ecography, 40, 913-929.
26. Rodriguez-Galiano, V., et al. (2015). Machine learning predictive models for mineral prospectivity. Ore Geology Reviews, 71, 804-818.
27. Carranza, E. J. M. (2008). Geochemical Anomaly and Mineral Prospectivity Mapping in GIS. Elsevier.
28. GispoCoding & Geological Survey of Finland. eis_toolkit. https://github.com/GispoCoding/eis_toolkit
