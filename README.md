# Three inflations in spatial machine learning

**Random cross-validation overstates the skill of a spatially autocorrelated model. This repository
measures by how much, on three unrelated tasks with public data, and shows that "report spatial
cross-validation" is not a well-defined instruction either.**

**All five tools on one page: https://beici-dev.github.io/beici-dev/**

**Read the findings as a page: https://beici-dev.github.io/bc-prospectivity/**

[![Preprint](https://zenodo.org/badge/DOI/10.5281/zenodo.25000642.svg)](https://doi.org/10.5281/zenodo.25000642) [![Latest release](https://zenodo.org/badge/DOI/10.5281/zenodo.25206692.svg)](https://doi.org/10.5281/zenodo.25206692) Latest archived release: **[v1.1.3, 10.5281/zenodo.25206692](https://doi.org/10.5281/zenodo.25206692)**

**Written up for a general technical audience: [Your cross-validation score is inflated three times](https://dev.to/beicidev/your-cross-validation-score-is-inflated-three-times-and-use-spatial-cv-does-not-fix-it-1dj2)**

**中文版：[README.zh.md](README.zh.md)**

**Preprint: [10.5281/zenodo.25000642](https://doi.org/10.5281/zenodo.25000642)**

**Public corrections from comments.** The dev.to write-up initially attached "a factor of sixteen" to the 5,000-row vs 50,000-row pair (2.7); the sixteen belongs to the 1,000-row to 50,000-row endpoints (+0.0067 to +0.1107). The Covertype text now states that the main comparison uses 50 predictors (10 terrain + 40 soil) and the ablation uses 54 including the 4 wilderness indicators. Corrected copies are in `article-devto.md`, `article-en.md`, and `article-prospectivity.md`.

![Figure 1. Random versus spatial block cross-validation on three public tasks.](figures/three_domains.png)

*Figure 1. Random cross-validation versus spatial block cross-validation on three unrelated public tasks. The gap is task-dependent and spatial cross-validation is itself a family of numbers indexed by block size; the figure is regenerated from the tracked result tables by `src/fig3d.py`.*

All data public. All code here. CPU only, about six minutes end to end. A GitHub Actions workflow
re-runs the pipeline on every push.

---

## Three ways to use it

| | what you need | what you get |
| --- | --- | --- |
| **Read it here on GitHub** | nothing | the code and the outputs it produced |
| **Run it on Colab** | a Google account | an editable copy that runs in the browser |
| **Run it locally** | Python 3.10 or later | the same, on your own machine |

The notebook committed here has its outputs saved, so the GitHub view shows what the code produces
without running anything. The Colab link is a convenience rather than an archive: it depends on an
undocumented Google URL scheme and now asks for a sign-in. The durable copies are this repository and
the Zenodo-archived release.

### Run it in your browser

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/beici-dev/bc-prospectivity/blob/main/quickstart.ipynb)

No install. The notebook loads the data, runs both splits with and without the coordinate
columns, and prints the verdict.

### Test it on your own data in 30 seconds

```bash
python src/64_quick_ablation.py
```

Runs on a bundled public dataset with no setup. It removes the location-encoding columns, reruns both
cross-validations, and tells you which of the two causes you have:

```
                        random CV  spatial CV   inflation
without location           0.9276      0.9223     +0.0053
with location              0.9676      0.9304     +0.0371
```

Point `load_my_data()` at your own arrays and it gives the same verdict for your model.

## Run it

```bash
git clone https://github.com/beici-dev/bc-prospectivity
cd bc-prospectivity
python -m venv .venv
.venv/Scripts/activate          # Windows;  source .venv/bin/activate on macOS/Linux
pip install -r requirements.txt

python src/64_quick_ablation.py   # 30 seconds, no download, bundled public data
python src/99_reproduce.py        # the headline numbers in the manuscript
```

`99_reproduce.py` needs `data/`, which `src/00_download.py` fetches from the public
sources (BCGS, DataBC, USGS, HydroRIVERS). `64_quick_ablation.py` needs nothing.

## The four results

### 1. The inflation is reproducible across unrelated domains

| | Mineral prospectivity (BC) | UCI Covertype |
| --- | ---: | ---: |
| Random 5-fold CV | 0.922 | 0.940 |
| Spatial block CV | 0.876 | 0.899 |
| **Inflation** | **+0.046** | **+0.041** |

Two unrelated feature sets (60 geochemical elements vs 50 topographic and soil variables: 10 continuous terrain variables + 40 soil-type indicators, with the 4 wilderness indicators excluded from the main comparison), two unrelated
label processes, the same magnitude. The Covertype gap resamples to **+0.0413, 95% CI [+0.0346, +0.0484]**,
positive in all 300 block-bootstrap replicates.

`src/52_covertype.py` · `src/53_covertype_ci.py` · `src/99_reproduce.py`

### 2. Spatial CV is a family of numbers, not a number

Holding data, features and model fixed and changing **only the block size**:

| Covertype block | Spatial CV AUC | Inflation |
| ---: | ---: | ---: |
| 1,000 rows | 0.933 | +0.007 |
| 5,000 | 0.898 | +0.041 |
| 50,000 | 0.829 | **+0.111** |

Across the whole sweep the inflation runs from **+0.0067** at 1,000 rows to **+0.1107** at 50,000 rows, a factor of sixteen from one design choice. The intermediate steps are not small either: the 5,000-row value is **+0.0413**, bootstrap interval **[+0.0346, +0.0484]**.

British Columbia shows the same shape, 0.027 at 0.5° to 0.076 at 3°.

**Two papers using the same data and model can differ by 0.05 AUC in British Columbia and 0.10 on Covertype on that choice alone, and the field has no convention for which point to quote.**

`src/54_covertype_blocks.py` · `src/61_block_ci.py` · `figures/block_size_curve.png`

### 3. Withholding the targets costs more than the split choice

Excluding every sample within 25 km of all 195 known ore-grade deposits and retraining:

| Evaluation | Top-10% capture | Lift over random |
| --- | ---: | ---: |
| In-region spatial CV | 62.7% | **6.3x** |
| True holdout | 34.2% | **3.4x** |

Roughly half the reported skill — a larger loss than the random-versus-spatial gap itself.

The two rows answer different deployment questions: in-region spatial CV measures interpolation within the surveyed region, while the true holdout removes every sample within 25 km of the 195 known deposits before training (44,047 training samples, 478 positives, 1.09%) and tests on the 117 withheld positive samples spanning 49.1–57.8°N, 131.4–117.2°W. Report both with their positive counts and coverage rather than treating one as a replacement for the other.

`src/23_holdout.py`

### 4. It is not autocorrelation, it is location

The strongest single demonstration, on a third dataset (California housing, 20,640 census tracts). Same
data, same model, same target - the only difference is whether the model gets two coordinate columns:

| Block size | Without coordinates | With coordinates | Inflation without | Inflation with |
| ---: | ---: | ---: | ---: | ---: |
| 0.25° | 0.9228 | 0.9396 | **+0.005** | **+0.028** |
| 0.50° | 0.9223 | 0.9304 | +0.005 | +0.037 |
| 1.00° | 0.9231 | 0.9266 | +0.005 | **+0.041** |

**Without coordinates the inflation is 0.005 - essentially nothing. With them it is 0.041, matching the other
all three domains.** Autocorrelation in the predictors is not what inflates the score; the ability of the
predictors to say *where a sample is*, is.

Six synthetic experiments agree, and four plausible settings that seemed obvious failed to reproduce the
effect at all: autocorrelated predictors with a label fully determined by them give an honest estimate
(-0.003 to +0.001). The one that works is categorical location-encoding plus an unobserved autocorrelated
component, positive in 80 of 80 runs.



**Covertype corrects this, and the correction matters.** The main comparison above uses the 50-predictor terrain+soil configuration; the ablation here includes all 54 predictors (10 continuous terrain variables, 4 wilderness-area indicators, and 40 soil-type indicators), of which the last 44 are categorical identifiers of place. Deleting all 44 moves the inflation by 0.0006 - from +0.0392 to +0.0386.

| Predictors | Count | Random CV | Spatial CV | Inflation |
| --- | ---: | ---: | ---: | ---: |
| quantitative + soil + wilderness | 54 | 0.9377 | 0.8985 | +0.0392 |
| quantitative + soil | 50 | 0.9332 | 0.8945 | +0.0388 |
| quantitative only | 10 | 0.9209 | 0.8823 | +0.0386 |

The ten remaining terrain variables are themselves smooth spatial fields - elevation and distance-to-water
are continuous functions of position at the same length scale as the label. California's six socio-economic
predictors are not.

So the precise statement is: **what inflates the score is whether the predictor set contains variables that
are smooth functions of position at the length scale over which the label is autocorrelated.** A categorical
region id is the crudest such variable and the easiest to remove; a terrain covariate is the hard case,
because it is both a legitimate predictor and a proxy for place, and no ablation separates the two.

Which makes the test a diagnostic rather than a recipe:

| Your predictors | Does removing coordinates help? |
| --- | --- |
| not spatial fields (California) | **decisive**: 0.041 to 0.005 |
| themselves spatial fields (Covertype, geochemistry) | **uninformative**: 0.039 to 0.039 |

`src/63_california.py` · `src/65_covertype_ablation.py` · `src/60_simulation_replicates.py`

**Locatability: a correlate of the inflation, not a demonstrated cause.** Train a classifier to predict which
spatial cell a sample came from, using only the features the model will see. Across four configurations it
tracks the inflation:

| Dataset | Predictors | Locatability | Coordinates given? | Inflation |
| --- | --- | ---: | --- | ---: |
| California | 6 socio-economic | **3.8x** | no | +0.005 |
| California | 6 socio-economic | high by construction | yes | +0.041 |
| UCI Covertype | 10 terrain + 40 soil | **22.5x** | no | +0.041 |
| British Columbia | 60 stream-sediment elements | **22.6x** | no | +0.046 |

Chance is 0.04 in every row. The geochemical elements locate a sample 22.6x better than chance not because
anyone put coordinates in the matrix, but because a regional geochemical survey *is* a map.

**But it is a correlate, not a cause.** Two direct manipulations of locatability moved the inflation the
other way - adding a nuisance location id raised locatability from 18.0 to 24.3 while lowering the inflation
from 0.0489 to 0.0413, and adding noise to coordinates lowered locatability from 25.0 to 17.9 while raising
the inflation from 0.0031 to 0.0496. Report it as a description of which regime you are in, not as a
prediction.

`src/66_range_groups.py` · `src/67_residual_structure.py` · `src/68_locatability.py` · `src/69_locatability_bc.py`


---

## Also in here

- **Detection limits are model-dependent.** Trees are rank-invariant: handling below-detection values
  changes AUC by -0.001. Logistic regression loses 0.031. `src/06_linear_check.py`
- **You need about 480 positive samples.** The learning curve has a knee there; below it almost every
  other result is a sample-size artefact. `src/19_learning_curve.py`
- **Feature engineering moves the number less than the noise.** Five attempts, -0.016 to +0.013.
  `src/05_ablation.py` · `src/41_stratigraphy_full.py`
- **A hand-written Weights of Evidence baseline loses by 0.229 AUC — but not because of conditional
  independence.** Cutting sixty correlated layers to eight curated ones made it slightly *worse*
  (0.659 to 0.643). The deficit is the additive functional form. `src/40_wof_fair.py`
- **Quantile mapping, a standard cross-survey harmonisation technique, makes transfer worse**
  (0.796 to 0.719 on porphyry Cu). Absolute thresholds transfer better than rank thresholds.
  `src/45_quantile_map.py`
- **Ten percent local labels recover cross-border transfer** (epithermal 0.620 to 0.775, skarn 0.598 to
  0.780). The bottleneck is label availability, not feature harmonisation. `src/46_fewshot.py`

---

## The engineering

```bash
python src/00_download.py      # public data: BCGS, DataBC, USGS, HydroRIVERS
python src/99_reproduce.py     # every headline number in the manuscript
python src/100_mkdocx.py       # rebuild MANUSCRIPT.docx from the tracked builder
```

- `src/prospectivity/` — small library: label construction, feature assembly, spatial CV, metrics
- `src/50_*` to `src/61_*` — the experiments behind the manuscript
- `MANUSCRIPT.docx` / `MANUSCRIPT.pdf` — 25 pages, 24 tables, 6 figures, 28 references
- `COVER-LETTER.md`

A one-line sanity check runs in CI: if the headline AUC drops below 0.85 the build fails.

---

## Honest notes

Two numbers in earlier drafts of this work were wrong and were corrected in public: the magmatic Ni-Cu
score (0.529, quoted as chance, was produced by a non-standard configuration; the standard one gives
0.619) and the deposit-type ranking (block-bootstrap intervals overlap across five of six families, so
only porphyry Cu is reliably best). Both corrections are recorded in `RESULTS.md`.

Two public comment corrections are also recorded: the dev.to write-up initially attached "a factor of sixteen" to the 5,000-row vs 50,000-row pair (2.7), whereas it belongs to the 1,000-row to 50,000-row endpoints (0.0067 to 0.1107); the corrected text is in `article-devto.md`, `article-en.md`, and `article-prospectivity.md`. The Covertype text now states explicitly that the main comparison uses 50 predictors and the ablation adds the 4 wilderness indicators to reach 54.

The synthetic reproduction identifies sufficient conditions, not necessary ones, and its mean gap (0.027)
sits below the empirical range.

`RESULTS.md` has 22 batches of experiments including every negative result. `PROTOCOL.md` has the
fourteen checks this project applies to itself. `LITERATURE.md` positions the work against the closest
published tool.

---

## Data

BC Regional Geochemical Survey (BCGS GeoFile 2020-08) · MINFILE (DataBC) · USGS National Geochemical
Survey · USGS MRDS · HydroRIVERS v1.0 · UCI Covertype. All public.

MIT licensed.

## Related

- [sedchem](https://github.com/beici-dev/sedchem) - [doi:10.5281/zenodo.24984737](https://doi.org/10.5281/zenodo.24984737). A harmonised compilation of marine sediment geochemistry from PANGAEA.
- [petrocalc](https://github.com/beici-dev/petrocalc) - [doi:10.5281/zenodo.24985366](https://doi.org/10.5281/zenodo.24985366). Standard petrological calculations, validated against the literature.
- [grainstat](https://github.com/beici-dev/grainstat) - [doi:10.5281/zenodo.24985394](https://doi.org/10.5281/zenodo.24985394). Grain size statistics for siliciclastic sediment.

All of them are by the same author and share one idea: a number is only worth reporting if someone can check it.
