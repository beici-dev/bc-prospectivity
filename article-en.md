# Your cross-validation score is inflated three times, and 'use spatial CV' does not fix it

I measured how much a machine-learning score inflates when you validate spatial data the way almost everyone does. Then I measured it again on a completely unrelated dataset. Then I found the inflation is not one number at all.

Everything below comes from public data and code I can hand you: **https://github.com/beici-dev/bc-prospectivity** (DOI [10.5281/zenodo.25000642](https://doi.org/10.5281/zenodo.25000642)).

## Three datasets, same mistake

Task one is mineral prospectivity: 65,008 stream-sediment geochemical samples and 15,142 mineral occurrences from British Columbia, Canada. Target: porphyry copper, 1,397 positive samples.

Task two is the UCI Covertype benchmark: 581,012 forest survey points, 50 topographic and soil predictors (10 continuous terrain variables + 40 soil-type indicators; the 4 wilderness indicators are excluded from the main comparison), target Spruce/Fir.

Nothing in common except one property: **nearby observations are not independent.**

| | British Columbia | Covertype |
| --- | ---: | ---: |
| Random 5-fold CV | 0.922 | 0.940 |
| Spatial block CV | 0.876 | 0.899 |
| **Inflation** | **+0.046** | **+0.041** |

Same features, same model, only the split changes. Four to five AUC points, twice, in unrelated domains. The Covertype gap resamples to +0.0413 with a 95% interval of [+0.0346, +0.0484] - positive in all 300 block-bootstrap replicates.

So far this is the well-known story. Here is the part I did not expect.

## "Use spatial cross-validation" is not a well-defined instruction

Holding the data, the features and the model fixed, and changing **only the block size**:

| Covertype block size | Spatial CV AUC | Inflation |
| ---: | ---: | ---: |
| 1,000 rows | 0.933 | +0.007 |
| 5,000 | 0.898 | +0.041 |
| 10,000 | 0.879 | +0.061 |
| 50,000 | 0.829 | +0.111 |

Across the whole sweep the inflation runs from +0.0067 at 1,000 rows to +0.1107 at 50,000 rows, **a factor of sixteen from one design choice**. The 5,000-row value is +0.0413 [+0.0346, +0.0484].

British Columbia shows the same shape, 0.027 at 0.5° to 0.076 at 3°.

Two people with identical data and identical models can report AUCs more than 0.07 apart, both call it "spatial cross-validation", and neither be lying. The field has no convention for which point on that curve to quote.

The fix is not complicated, it is just rarely done: measure the autocorrelation range first, set the block size from it, and report the curve rather than a point.

```python
from libpysal.weights import KNN
from esda.moran import Moran

w = KNN.from_array(coords_km, k=8)
w.transform = "r"
print(Moran(y, w, permutations=999).I)   # 0.68 on the BC data

# then a block id per row, sized from the correlogram range
from sklearn.model_selection import GroupKFold
for train, test in GroupKFold(n_splits=5).split(X, y, block_id):
    ...
```

On my data Moran's I of the target is 0.680, and the correlogram does not reach zero even at 300 km. It falls below 0.05 at about 100 km, which is why 1-degree blocks are the minimum defensible choice here - not because 1 degree is a natural unit.

## Withholding the targets costs more than the split

Spatial cross-validation is not the honest number either. I withheld every sample within 25 km of all 195 real ore-grade deposits and retrained:

| Evaluation | Top-10% capture | Lift over random |
| --- | ---: | ---: |
| In-region spatial CV | 62.7% | 6.3x |
| True holdout | 34.2% | 3.4x |

Roughly half the reported skill. **That loss is bigger than the random-versus-spatial gap itself.**

## The cleanest test: remove two columns

Everything above rests on a claim about *why* the inflation happens. That claim can be tested directly on a third dataset, with a single controlled change.

California housing: 20,640 census tracts, target = house value above the 80th percentile (20.0% positive). Six socio-economic predictors. Latitude and longitude are available and can be given to the model or withheld. Nothing else differs.

| Block size | Without coordinates | With coordinates | Inflation without | Inflation with |
| ---: | ---: | ---: | ---: | ---: |
| 0.25° | 0.9228 | 0.9396 | **+0.005** | **+0.028** |
| 0.50° | 0.9223 | 0.9304 | +0.005 | +0.037 |
| 1.00° | 0.9231 | 0.9266 | +0.005 | **+0.041** |

Without coordinates the inflation is 0.005 - effectively nothing, at every block size. Add two columns and it becomes 0.041, exactly the range measured on the other two datasets.

**Autocorrelation in the predictors is not what inflates the score. The ability of the predictors to say where a sample is, is.**

Note also that the block-size dependence only appears in the coordinate-included column. When the model cannot identify location at all, the curve is flat.

## The same test on Covertype, and the correction it forces

I ran the ablation on the forest data too, and it does not behave the same way.

Covertype has 54 predictors in total: 10 continuous terrain variables, 4 wilderness-area indicators, and 40 soil-type indicators. The main comparison above uses the 50-variable terrain+soil subset; this ablation adds the 4 wilderness indicators to reach 54. The last 44 name a place. Deleting all 44:

| Predictors | Count | Random CV | Spatial CV | Inflation |
| --- | ---: | ---: | ---: | ---: |
| quantitative + soil + wilderness | 54 | 0.9377 | 0.8985 | +0.0392 |
| quantitative + soil | 50 | 0.9332 | 0.8945 | +0.0388 |
| quantitative only | 10 | 0.9209 | 0.8823 | +0.0386 |

The inflation moves by 0.0006 across the whole range. Depriving the model of every variable that names a region does not touch it.

Because the ten remaining terrain variables are themselves smooth spatial fields. Elevation and distance-to-water are continuous functions of position at the same length scale as the label, so a model given only those still knows roughly where a row sits. California's six socio-economic predictors vary within a block as much as between blocks; remove latitude and longitude and there is nothing left to recover position from.

So the precise claim, and the one I now think is correct:

**What inflates the score is whether the predictor set contains variables that are smooth functions of position at the length scale over which the label is autocorrelated.**

A categorical region id is the crudest such variable, and the easiest to delete. A terrain covariate is the hard case: it is simultaneously a legitimate predictor and a proxy for place, and no ablation can separate the two roles.

That makes the test a diagnostic rather than a recipe:

| Your predictors | Does removing coordinates help? |
| --- | --- |
| not spatial fields (California) | **decisive** - 0.041 down to 0.005 |
| themselves spatial fields (Covertype, geochemistry) | **uninformative** - 0.039 to 0.039 |

In the second case the only available remedy is still blocked validation with a block size justified from the correlogram. What you cannot do is delete your way out of it.

## One number that tracks the problem (a correlate, not a cause)

After the Covertype result I tried three explanations for why the ablation works in one dataset and not the other. Two of them failed.

Predictor autocorrelation range: MedInc and HouseAge in the California data have variogram ranges over 100 km, like the label. Doesn't separate the cases. Grouping predictors by range and re-running: long-range group +0.0088, short-range group +0.0086, both six together +0.0053. Doesn't separate them either. Residual spatial structure (eta-squared of out-of-fold residuals within blocks): 0.032 for California against 0.039 for Covertype, an eight-fold difference in inflation from near-identical residuals. Also fails.

What does work is measuring the claim directly. Train a classifier to predict which spatial cell a sample came from, using only the features the model will see, and report how much better than chance it does:

| Dataset | Predictors | Locatability | Coordinates given? | Inflation |
| --- | --- | ---: | --- | ---: |
| California | 6 socio-economic | **3.8x** | no | +0.005 |
| California | 6 socio-economic | high by construction | yes | +0.041 |
| UCI Covertype | 10 terrain + 40 soil | **22.5x** | no | +0.039 |
| British Columbia | 60 stream-sediment elements | **22.6x** | no | +0.046 |

Chance is 0.04 in every row.

Three unrelated domains, one monotone relationship. Where the features locate a sample 22 times better than chance, the inflation is 0.041 to 0.046 and deleting categorical identifiers does nothing, because the continuous predictors carry the same information. Where they manage 3.8 times, the inflation is 0.005.

The geochemical elements locate a sample 22.6 times better than chance not because anyone put coordinates in the matrix, but because a regional geochemical survey **is a map**: each element's concentration is a smooth field over the same terrain whose geology the model is trying to predict.

I tried to turn this into something stronger, and failed twice.

First, adding a location id that carries no information about the label: locatability rose from 18.0 to 24.3 while the inflation *fell* from 0.0489 to 0.0413, and making the id finer lowered it further. The model shifts weight from the smooth predictors onto the useless id, and its reliance on the real spatial proxies drops.

Second, adding noise to coordinate features: locatability fell from 25.0 to 17.9 while the inflation *rose* from 0.0031 to 0.0496. The noise destroys the model's ability to predict at all, so it falls back on the smooth predictors.

Both manipulations change two things at once, and in both cases the second effect dominated.

So the honest claim is narrower than the one I wanted. Locatability distinguishes the four real configurations, but those configurations differ in more than locatability, and manipulating locatability directly does not reproduce the pattern. It is a correlate in this sample, not a demonstrated cause, and it should not be used as a decision rule. It is worth reporting because it is cheap and interpretable, not because it is a law.

## What actually causes it (I was wrong at first)

I assumed autocorrelation in the predictors was enough to create the leak, and tried to reproduce it in simulation.

It is not enough. Data with strong spatial autocorrelation, where the label is fully determined by the predictors, gives an honest random-CV estimate: -0.003 to +0.001. Four different synthetic settings failed to produce any inflation.

What does reproduce it is a specific combination: **categorical predictors that encode where you are**, together with **an unobserved autocorrelated component that drives part of the label**. Across twenty seeds and four configurations, the gap was positive in eighty of eighty runs, mean +0.027.

That is exactly the situation in regional geochemistry: the survey grid locates a sample precisely, and explains the geology only partly.

## A number I had to publish a correction for

For a while this project reported that magmatic Ni-Cu prospectivity scored AUC 0.529 - chance. I wrote it up as a scale mismatch: the ore body is tens of metres across, one sample integrates a catchment of tens of km².

Then I checked why. One script was using 86 features (including 26 engineered geological ratios); the rest of the project used 60.

| Deposit type | 86 features | 60 features |
| --- | ---: | ---: |
| Porphyry Cu | 0.879 | 0.876 |
| VMS | 0.779 | 0.785 |
| Skarn | 0.766 | 0.756 |
| **Magmatic Ni-Cu** | **0.529** | **0.619** |

Every other family moved by less than 0.01. Only the family with 118 positive samples cared. Adding 26 features to the smallest dataset was a net loss, and the "chance" result was an artifact of that one configuration.

The corrected number is 0.619 - still the weakest of six families, still consistent with the scale argument, but **weak, not absent.** It is in the repo, corrected in eight files, with the old number visible in the history.

## Two things that are easy to get wrong

**Residual autocorrelation is not a validity check.** Random CV leaves *whiter* residuals than spatial CV (Moran's I +0.473 against +0.510) because under a random split the model absorbs the spatial signal into its predictions. Low residual autocorrelation can be a symptom of leakage, not a sign of health.

**Detection limits are model-dependent.** In geochemistry a negative value means "below detection limit" (its absolute value is the limit), but a negative longitude means west. Trees are rank-invariant and ignore the substitution entirely (-0.001). A logistic regression on the same data lost 0.031. The universal danger is that `log(-1)` is NaN and those rows disappear silently.

## A short protocol

If you take any of this seriously:

1. Measure the autocorrelation range before choosing anything. A correlogram costs minutes.
2. Set the block size from that range, not from the sample count, and report both.
3. Report the curve, not a point. Three block sizes are enough.
4. Distinguish the split choice from the target-withholding test. The second is stronger.
5. Give intervals that resample spatial units, not observations.
6. Report precision against the base rate, not AUC alone. At a 2.85% positive rate, AUC 0.88 and precision 0.17 describe the same model, and only the second is actionable.

## What this does not say

It does not propose a new estimator. It does not say spatial cross-validation should be abandoned - it says the number it returns is a design choice rather than a measurement, and that the same is true of the holdout.

Everything runs on CPU in about six minutes, and a GitHub Actions workflow re-runs the pipeline on every push.

**Code, data, manuscript:** https://github.com/beici-dev/bc-prospectivity
**DOI:** [10.5281/zenodo.25000642](https://doi.org/10.5281/zenodo.25000642)
**Findings page:** https://beici-dev.github.io/bc-prospectivity/

If you have a spatial model in production with a random-split score attached to it, the number is probably optimistic by four to five points, and you can find out how much in an afternoon.

---

*Correction, 2026-12-11: an earlier version paired the 5,000-row and 50,000-row values with the phrase "a factor of sixteen", which is 2.7, not 16. The sixteen holds for the 1,000-row to 50,000-row endpoints (+0.0067 to +0.1107). Raised by Nuncius in the comments.*
