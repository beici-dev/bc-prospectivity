beici-dev
Independent researcher
z1215565586@gmail.com

[Date]

The Editors
Machine Learning: Science and Technology

Dear Editors,

Please consider the enclosed manuscript, **"Three inflations in spatial machine learning, measured on
three public spatial tasks"**, for publication as a research paper.

## What the paper does

Models trained on spatially autocorrelated data are almost always validated with randomly drawn folds.
That practice inflates the reported score, and the literature has begun to say so. This paper measures
how much, on three unrelated tasks with fully public data, and then asks why.

We report four results. The first three are quantitative; the fourth is the one we did not expect, and it is the one we would lead with.

1. **The inflation is reproducible across domains.** Random cross-validation overstates AUC by 0.050 on a
   mineral prospectivity task (65,008 geochemical samples, 15,142 mineral occurrences, British Columbia),
   by 0.041 on the UCI Covertype benchmark (581,012 points), and by 0.041 on California housing (20,640
   census tracts). Three unrelated feature sets, three unrelated label processes, the same magnitude.

2. **Spatial cross-validation is itself a family of numbers, not a number.** Holding data, features and
   model fixed and changing only the block size moves the measured inflation from 0.007 to 0.111 on
   Covertype - a factor of sixteen - and from 0.036 to 0.085 on the geoscience task. The two ends of the
   Covertype curve have non-overlapping bootstrap intervals, +0.0413 [+0.0347, +0.0484] at 5,000 rows
   against +0.1107 [+0.0886, +0.1437] at 50,000. "Report spatial cross-validation" is therefore not a
   well-defined instruction: without the block size and the justification for it, a spatial CV score is
   an arbitrary point on a curve that the field has no convention for choosing.

3. **A holdout that withholds the targets costs more than the split choice.** Excluding every sample
   within 25 km of all 195 known deposits drops the apparent lift from 6.3x to 3.4x - roughly half the
   reported skill, which is larger than the random-versus-spatial gap itself.

4. **It is not autocorrelation, it is location.** This is the finding we would lead with, and it can be
   demonstrated with a single controlled change. On the California data, withholding two coordinate
   columns from the model and changing nothing else reduces the measured inflation from 0.041 to 0.005:
   at 1-degree blocks, 0.968 against 0.927 with coordinates, 0.928 against 0.923 without them. The block
   size dependence disappears at the same time. Six synthetic experiments agree - autocorrelated predictors
   whose label is fully determined by them give an honest random-CV estimate (-0.003 to +0.001) - but the
   California ablation is the version a reader can check in an afternoon on their own data, and we provide
   a script that does it.

The paper also reports two negative results that we think are worth publishing. Quantile-mapping one
survey onto another's distribution, a standard harmonisation technique, makes cross-region transfer
worse (0.625 to 0.449 on one deposit type), because it converts absolute thresholds into rank thresholds
and the ranks do not mean the same thing in a different region. And a hand-written Weights of Evidence
baseline underperforms a learned classifier by 0.229 AUC, but the deficit is not the conditional
independence violation usually blamed for it: cutting sixty correlated layers to eight curated ones made
it slightly worse.

## Why this journal

The paper is a methodological result about how machine learning is evaluated, motivated by and measured
on scientific problems. That is category (ii) of your scope. It is not a geoscience case study with an
ML model attached: the second domain is a standard ML benchmark, and the mechanism section is a
controlled simulation rather than a field result.

We also think the reproducibility posture fits the journal's stated aims. Every number regenerates from
one entry point, the repository runs on CPU in about six minutes, a GitHub Actions workflow re-runs the
pipeline on every commit and fails if the headline metric drops below threshold, and all data are public
(BC Geological Survey, DataBC, USGS, HydroRIVERS, UCI). Earlier drafts of this work quoted scores that
differed between scripts; that inconsistency was found and removed, and the manuscript says so.

## Statements

- The manuscript is not under consideration elsewhere and has not been published previously. A preprint
  may be posted to EarthArXiv; we will indicate the DOI here if so.
- All authors have approved the submission and declare no competing interests.
- The author is an independent researcher with no institutional affiliation. The work was carried out
  using public data and open-source software only, and every result is reproducible from the public
  repository without institutional resources; the pipeline runs on a CPU in about six minutes.
- Data and code: https://github.com/beici-dev/bc-prospectivity (MIT). Archived release with a DOI: https://doi.org/10.5281/zenodo.24958028. The manuscript contains a data and
  code availability statement naming every source.
- The manuscript is [19] pages with [14] tables and [3] figures, and [28] references, of which 75% are
  from 2021 or later.
- We are happy to suggest reviewers with expertise in spatial cross-validation and in evaluation of
  spatial predictive models; we have deliberately not named anyone whose work we cite in a critical
  light.

## A note on what this paper does not claim

It does not propose a new estimator, and it does not claim that spatial cross-validation should be
abandoned. It claims that the number a spatial cross-validation reports is a design choice rather than a
measurement, that the same is true of the holdout, and that most of what an analyst adds to the model
changes the score by less than the noise. We would rather publish that with intervals attached than
publish another map with a high AUC.

Thank you for considering the manuscript.

Yours sincerely,

beici-dev
Independent researcher
z1215565586@gmail.com
