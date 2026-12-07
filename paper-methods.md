# Eight checks before you trust a spatial prediction model

*A methodological note from a porphyry-copper prospectivity study in British Columbia*

---

## Abstract

Machine-learning prospectivity maps are increasingly published, and most of them report a single
cross-validated AUC. Using 65,008 stream-sediment samples and 15,142 mineral occurrences from
British Columbia, I ran a series of controlled ablations to measure how much each methodological
choice moves that number. The result is uncomfortable: every feature-engineering attempt I tried
(geological ratios, stratigraphy, local-background anomalies, soft labels) changed AUC by 0.003 to
0.013, all inside the sampling noise of 0.03. Choices about how the task is defined and how the model
is validated moved it by 0.046 to 0.184. A true holdout — withholding all data within 25 km of the 195
real deposits — cut the apparent lift from 6.3x to 3.4x. I also caught a leak in my own first
soft-label result, which had inflated a +0.013 effect to +0.043. This note lists eight checks, in the
order I would apply them, each with the measured cost of skipping it.

---

## 1. Why this note exists

Prospectivity mapping has a well-known failure mode: the reported performance is a property of the
evaluation, not of the geology. The literature is full of AUC values above 0.9, and most of them
cannot be reproduced as exploration skill.

The usual advice — use spatial cross-validation — is correct but incomplete. It is one of eight
things that matter, and in my experiments it was not the largest.

Everything below comes from one study, so treat the specific numbers as a case report rather than
universal constants. The *ordering* of effects, however, was consistent across every variant I tried.

---

## 2. Data and task

| Item | Detail |
| --- | --- |
| Geochemistry | BCGS GeoFile 2020-08, 65,008 samples, 133 analytical columns, 72 elements |
| Occurrences | MINFILE (DataBC), 15,142 deposits and prospects with a genetic classification |
| Sample types | 51,299 stream sediment, 9,180 lake sediment, 4,491 moss (stream + lake used) |
| Coverage | 1 sample per ~14 km², more than 80% of the province |

Task: binary classification of sample locations. A sample within 2 km of a porphyry-family occurrence
(L01-L04, n = 1,813) is positive; a sample beyond 10 km is negative; the 2-10 km buffer is discarded.
That leaves 48,980 labelled samples with 1,397 positives (2.85%) in 115 spatial blocks of 1° x 1°.

Features: 60 elements, one analytical method per element (the method that detects the most samples),
negative values interpreted as below-detection-limit and replaced with half the limit, then log
transformed.

Model: scikit-learn `HistGradientBoostingClassifier`, class-balanced, fixed seed.

Metrics: AUC and capture rate. Capture rate is the share of known occurrences that fall inside the
highest-scoring X% of the area. Accuracy is meaningless when positives are 2.85% of the data.

---

## 3. The eight checks

### Check 1. Can you explain your positive class to a geologist?

`Showing` accounts for 1,274 of the 1,813 porphyry-family occurrences. Many are a mineral stain on an
outcrop. A producing mine and a stain are not the same thing.

Training on all of them: AUC 0.879. Training only on producers, past producers and developed prospects
(195 occurrences, 117 positive samples): **0.695**.

It is tempting to conclude that stricter labels are worse. They are not — see Check 5. The 195
occurrences are simply too few to train on. Train on the loose set, report on the strict subset; that
combination gives **0.858** on the deposits that actually matter.

### Check 2. Are your test samples in the same spatial block as your training samples?

Random splits: **AUC 0.929, capture 74.9%**.
Spatial block CV (1°): **AUC 0.876, capture 62.7%**.

Inflation: **+0.054 AUC**. A block bootstrap over 1,000 resamples puts the spatial estimate at
[0.847, 0.903]; the random-split value sits outside that interval, so this is bias, not noise.

Adjacent stream-sediment samples drain adjacent catchments. A random split hands the model its
neighbours and calls the result skill.

### Check 3. Is your improvement outside the confidence interval?

Fold-to-fold standard deviation here is 0.032. My four feature-engineering attempts:

| Attempt | AUC gain | Outside noise? |
| --- | ---: | --- |
| 26 geological log-ratios (K/Rb, Sr/Y, Cu/Mo, Ba/Sr, ...) | +0.003 | no |
| Stratigraphic unit as a categorical feature | +0.005 | no |
| Local-background anomaly values (log ratio to the median of 50 neighbours) | +0.011 | no |
| Soft distance-decay labels | +0.013 | no |

Anomalies alone, without absolute concentrations, were **worse by 0.074** — absolute values carry the
regional-scale information (which terrane, what background) that anomalies discard. The two scales are
complementary, but the combination still does not clear the noise floor.

**Four attempts, four null results.** When a paper reports that feature X significantly improved
performance, the first question is whether the interval was computed.

### Check 4. How did you handle values below the detection limit?

In these tables a negative analysis value means "below detection limit" and its absolute value is that
limit. A negative longitude means west. The same sign means two different things.

The consequence is model-dependent:

| Model | Detection limits handled | Raw negatives |
| --- | ---: | ---: |
| Gradient-boosted trees | 0.876 | 0.877 |
| Logistic regression | 0.868 | 0.837 |

Trees are invariant: they only see rank, and swapping one constant for another moves no split point.
Linear models lose **0.031**. The widely repeated warning is therefore true for linear models, neural
networks and anything distance-based, and false for tree ensembles.

What is universal: `log(-1)` is NaN, and pandas will drop those rows without telling you.

### Check 5. How many positives do you have?

A learning curve, holding the negatives fixed:

| Positives | AUC |
| ---: | ---: |
| 60 | 0.606 |
| 120 | 0.724 |
| 240 | 0.801 |
| 480 | 0.858 |
| 900 | 0.868 |
| 1,397 | 0.876 |

The knee is near **480**. Below it, performance is limited by sample size, not by method.

This is what Check 1 was really measuring: 117 positives sit at ~0.72 on this curve, and the observed
0.695 matches. The strict-label result is predictable, not mysterious.

### Check 6. Are you reporting fit or prospective skill?

Cross-validation still lets the model see the neighbourhood of the deposits. A genuine prospective test
withholds them.

I removed everything within **25 km of all 195 real deposits**, trained on what remained, and scored
the withheld locations:

| Evaluation | Top-10% capture | Lift over random |
| --- | ---: | ---: |
| In-region spatial CV | 62.7% | **6.3x** |
| True holdout | **34.2%** | **3.4x** |

Holdout AUC 0.856; median percentile of the withheld deposit samples 15.5% (i.e. the model places a
typical real deposit in the top sixth of the province, having never seen one).

**Spatial CV overstates prospective skill by roughly a factor of two.** Both numbers belong in the
paper.

### Check 6b. How far does it transfer?

Holding out entire regions, not just blocks:

| Evaluation | Train positives | Test positives | AUC | Capture |
| --- | ---: | ---: | ---: | ---: |
| Random 70/30 | 993 | 404 | **0.924** | 71.8% |
| Spatial CV, in-region | - | - | 0.876 | 62.7% |
| South to North | 843 | 554 | 0.821 | 45.1% |
| Hold out SE quadrant | 878 | 519 | 0.819 | 47.6% |
| West to East | 874 | 523 | 0.812 | 47.4% |
| Hold out NW quadrant | 847 | 550 | 0.793 | 40.9% |
| North to South | 554 | 843 | 0.766 | 37.0% |
| East to West | 523 | 874 | 0.749 | 33.9% |
| Hold out SW quadrant | 1,073 | 324 | **0.695** | 27.2% |

(Holding out the NE quadrant is not evaluable: it contains four positives. North-eastern BC is
foreland, geologically unrelated to the porphyry belts.)

Each additional layer of honesty costs performance: 0.924 random, 0.876 spatial, 0.70-0.82
cross-region. Difficulty is ordered by how similar the held-out region is to the training area and
how many deposits it contains. A model transferred to a new region should be recalibrated on a small
number of local known deposits rather than applied directly.

### Check 6c. Can it cross a survey boundary?

I trained on British Columbia and predicted in the United States, using USGS MRDS
(376 porphyry-Cu occurrences) and the USGS National Geochemical Survey (74,408 sites).

First, compare the two datasets element by element. Median ratio (US / BC):

| Agree within 2x | Disagree by more than 10x |
| --- | --- |
| Fe, Mg, Zn, Co, Cu, Ni, Cr, Mn, Li, V, P, U | **Na 62x, Zr 65x, Sn 40x, Nb 35x, K 23x, Sb 19x, Rb 17x, Bi 160x** |

This is not a unit error — Fe, Mg and Zn agree to within 15%. It is a difference in analytical
protocol: partial digestions under-recover resistant minerals, so zirconium, potassium and sodium come
out systematically low.

Transfer results:

| Setup | AUC |
| --- | ---: |
| Raw values, all 44 shared elements | 0.707 |
| Per-dataset z-standardisation | 0.692 |
| **Only the 12 elements that agree between surveys** | **0.801** |
| Reference: in-province spatial CV | 0.876 |

Three conclusions. The signal does transfer (0.707 is far above chance). Standardisation does not help,
so the discrepancy is not a location-scale shift. And restricting to comparable elements recovers
**+0.094**.

**Before claiming a model transfers between regions, compare per-element medians between the two
surveys.** It costs minutes and it separates geological difference from analytical difference.

There is a second-order trap, and it is not usually mentioned. **The harmonization filter is not
deposit-type-neutral.** Running four families through the same 12 comparable elements and the same
spatial folds:

| Family | 12 comparable elements | All 60 elements | Cost of harmonization |
| --- | ---: | ---: | ---: |
| **Epithermal** | **0.671** | **0.789** | **-0.118** |
| VMS | 0.542 | 0.569 | -0.027 |
| Porphyry Cu | 0.844 | 0.867 | -0.023 |

Epithermal systems are found through Au-Ag-As-Sb-Hg-Se-Te-Ba. Almost none of those survive the
harmonization filter, which leaves Cu and Zn. Porphyry Cu keeps Cu and Zn, which are close to what it
needs anyway.

So a transferability ranking computed on one shared feature set silently penalises the families whose
pathfinders were discarded. The cross-country ranking (porphyry 0.796, epithermal 0.625, skarn 0.613)
is real, but part of the epithermal drop is the feature set rather than the border.

**Check how many of each deposit type's characteristic pathfinders survive harmonization before
comparing transferability across types.**

### Check 7. Where does your method fail?

Same pipeline, six deposit families:

| Family | Occurrences | AUC | Strict-subset AUC |
| --- | ---: | ---: | ---: |
| Porphyry Cu | 1,813 | 0.879 | 0.858 |
| Orogenic Au | 1,029 | 0.818 | 0.862 |
| VMS | 352 | 0.779 | 0.707 |
| Skarn | 612 | 0.766 | 0.834 |
| Epithermal Au-Ag | 421 | 0.761 | 0.746 |
| **Magmatic Ni-Cu-PGE** | 144 | **0.619** | 0.562 |

Ni-Cu fails at chance. Not a tuning problem: a porphyry system has an alteration halo kilometres
across, while a magmatic sulphide body is tens to hundreds of metres across, and one sample integrates
a catchment of several to tens of km². The signal is diluted before it reaches the sample, and the
ultramafic host rocks raise the Ni-Cr background so the contrast is poor.

Note also that orogenic gold and skarn score *higher* on the strict subset than on the loose labels.
That is what a model finding ore rather than showings looks like.

### Check 8. Are your features learning something else?

Permutation importance, single fold versus five-fold mean:

| Rank | Single fold | Five-fold mean |
| --- | --- | --- |
| 1 | Ni (+0.076) | **Cu (+0.080 ± 0.017)** |
| 2 | Cu (+0.074) | Ni (+0.061 ± 0.020) |
| 5 | Th (+0.009) | **Sb (+0.007 ± 0.007)** |
| 6 | Eu (+0.007) | **W (+0.006 ± 0.005)** |

The single fold put nickel first for a porphyry copper target, which is not geologically sensible.
Averaged over folds, copper returns to first place and two genuine pathfinders, antimony and tungsten,
appear. **Single-fold permutation importance is not evidence.**

Ablation confirms the model is not simply a nickel detector: removing Ni costs 0.012, removing the
whole mafic group (Ni+V+Ti+Mg+Cr+Co) costs 0.023, but reducing to the classic porphyry suite
(Cu-Mo-Au-As-Sb-Ba-Sr-K-Rb-Th-U) costs 0.090. It uses the full geochemical spectrum, which means part
of what it learns may be rock type rather than mineralisation. That belongs in the limitations.

---

### Check 9. Is your block size derived or guessed?

Compute the correlogram — Moran's I of the target as a function of distance band — and read the range
off it.

| Band | Moran's I |
| ---: | ---: |
| 10 km | +0.666 |
| 25 km | +0.347 |
| 50 km | +0.140 |
| 100 km | +0.054 |
| 300 km | +0.010 |

Global Moran's I of the target is **0.680** (p = 0.001). It does not cross zero even at 300 km, and
falls below 0.05 at roughly 100 km — which is why 1-degree blocks (111 km) are the minimum defensible
choice here, and 3 degrees is conservative.

A counterintuitive corollary: **residual autocorrelation is not a validity check.**

| Split | AUC | Residual Moran's I |
| --- | ---: | ---: |
| Random CV | 0.928 | **+0.473** |
| Spatial CV | 0.881 | **+0.510** |

Random CV leaves *whiter* residuals precisely because the model has absorbed the spatial signal into
its predictions. Low residual autocorrelation can be a symptom of leakage, not a sign of health.

### Check 10. Does your map come with uncertainty?

A global AUC says nothing about how much to trust one pixel. Conformal prediction attaches a coverage
guarantee to each prediction set.

LAC conformal prediction, calibrated inside spatial folds, alpha = 0.10:

| Metric | Value |
| --- | ---: |
| Empirical coverage (nominal 90%) | **91.0%** |
| Positive-class set covers | **16.9% of the area** |
| Recall on known deposits | **68.1%** |
| Precision of that set | **31.2%** |
| Background rate | 7.75% |

Explore 17% of the province and roughly one site in three is near a known deposit — a 4.0x enrichment,
with a stated guarantee.

Two caveats. The guarantee is **marginal**, not conditional: a sub-region can be badly miscalibrated
while the overall coverage holds. And conformal methods assume exchangeability between calibration and
test data; spatial blocking deliberately breaks it. Coverage came out at 91.0% against a nominal 90%,
so the marginal guarantee survived here — but conditional coverage did not and cannot be assumed.

## 4. Ranked by effect size

| Intervention | AUC change | Category |
| --- | ---: | --- |
| Training labels loose vs strict (sample size) | -0.184 | task definition |
| Distance thresholds (negatives at 5 vs 20 km) | -0.092 | task definition |
| Cross-region transfer (south to north) | -0.11 to -0.055 | generalisation |
| Block size (0.5° vs 3°) | -0.049 | validation |
| Random vs spatial CV | **+0.054** | validation |
| Soft labels (after fixing a leak) | +0.013 | features/labels |
| Local-background anomalies | +0.011 | features |
| Model choice (GBDT vs logistic regression) | -0.008 | algorithm |
| Stratigraphy | +0.005 | features |
| Geological ratios | +0.003 | features |
| Detection limits (trees) | -0.001 | preprocessing |

Three model classes land within 0.011 of each other (GBDT 0.876, random forest 0.877, logistic
regression 0.868). The signal is in the data and the evaluation, not the algorithm.

**One comparison does separate cleanly, though.** A hand-written Weights of Evidence baseline (equal-
frequency bins, Laplace smoothing) on the same spatial folds:

| Config | Layers | WofE AUC | GBDT AUC |
| --- | ---: | ---: | ---: |
| All elements | 60 | 0.659 | **0.888** |
| Curated, less redundant | 8 | 0.643 | 0.780 |

I expected the conditional-independence assumption to explain the gap, and tested it by cutting from
60 correlated layers to 8 geologically motivated ones. WofE got *worse*, not better.

The real cause is the functional form: WofE is additive in log-odds and cannot represent interactions
("high Cu **and** high Mo" scores the same as "high Cu, low Mo"), and equal-frequency binning flattens
extreme values into the same bin as values just over the threshold. Trees handle both.

That is a decomposable explanation rather than "machine learning beats the classical method" — and the
baseline here is a plain implementation, not a fuzzy or regularised WofE, which would score higher.

---

## 5. A leak I made myself

I tried soft labels — weighting the 2-10 km buffer by exp(-d/3) instead of discarding it — and got
**+0.043 AUC**, larger than every feature attempt combined. Capture rose from 63.6% to 73.4%.

Then I asked why the gain was so large. The extra training samples had not been excluded from the
test folds' spatial blocks. They sit directly beside the test positives.

After excluding them: **+0.013**, inside the noise.

A single bookkeeping slip inflated an effect by a factor of 3.3. It raised no error and produced no
warning; the number simply looked better. Any spatial model should be asked whether its training
samples can be in the same block as the locations being predicted.

---

## 6. Limitations

1. **Stream sediments integrate catchments, not points** — and this is now measured, not just
   acknowledged. Using HydroRIVERS (117,847 reaches in the BC window), I matched every sample to its
   nearest reach, propagated downstream from each occurrence, and compared:

   | Training label | Train positives | AUC | Capture |
   | --- | ---: | ---: | ---: |
   | Distance <=2 km | 1,397 | 0.883 | 61.8% |
   | **Downstream and <=5 km** | 3,370 | **0.892** | **64.4%** |

   Of the 1,397 samples within 2 km of a deposit, **1,141 (81.7%) drain it and 256 do not**. The
   distance proxy is wrong on 18% of positives, which is why refining it changes the score so little —
   the crude rule was already 82% correct. Downstream alone, with no distance cap, is much worse
   (0.831): a sample a hundred kilometres below a deposit no longer carries its signal. Catchment is
   necessary but not sufficient.
2. Lake sediments (9,180 samples) are pooled with stream sediments despite more diffuse catchments.
3. Only 115 spatial blocks at 1°; within-block correlation remains. The 3° result (0.846) should be
   read as the conservative bound.
4. Stratigraphy was used at 121 grouped units; the full 814 units and the bedrock geology polygons
   were not used.
5. Held-out performance depends on how far the target deposits are from training data. The 25 km
   exclusion is one choice; 50 km would give a lower and arguably more honest number.

---

## 7. Reproducibility

Public data, CPU only, roughly six minutes end to end. A single entry point prints the headline table;
a GitHub Actions workflow re-runs the pipeline on every push and fails if the AUC drops below 0.85.
All figures and the intermediate tables are regenerated from scratch.

---

## 8. What I would tell a reviewer

Ask for the holdout number, not the cross-validated one. Ask how positives were defined and how many
there are. Ask for the confidence interval and whether it was computed over spatial blocks. Ask what
happens at a coarser block size. Ask which deposit types fail.

The answers separate a map that describes the training data from one that could guide exploration.
