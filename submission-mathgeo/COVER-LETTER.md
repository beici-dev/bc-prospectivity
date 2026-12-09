Dear Editors,

Please consider the enclosed manuscript, "Three inflations in spatial machine learning, measured on
three public spatial tasks", for publication as a research paper in Mathematical Geosciences.

## What the paper does

Models trained on spatially autocorrelated data are almost always validated with randomly drawn
folds. That practice inflates the reported score, and the literature has begun to say so. This paper
measures how much, on three unrelated tasks with fully public data, and then asks why.

We report four results.

1. The inflation is reproducible across domains. Random cross-validation overstates AUC by 0.050 on
   a mineral prospectivity task, by 0.041 on the UCI Covertype benchmark, and by 0.041 on California
   housing. Three unrelated feature sets, three unrelated label processes, the same magnitude.

2. Spatial cross-validation is itself a family of numbers, not a number. Holding data, features and
   model fixed and changing only the block size moves the measured inflation from 0.007 to 0.111 on
   Covertype, a factor of sixteen. The two ends of that curve have non-overlapping bootstrap
   intervals. "Report spatial cross-validation" is therefore not a well-defined instruction:
   without the block size and the justification for it, a spatial CV score is an arbitrary point on
   a curve that the field has no convention for choosing.

3. A holdout that withholds the targets costs more than the split choice. Excluding every sample
   within 25 km of all 195 known deposits drops the apparent lift from 6.3x to 3.4x, roughly half
   the reported skill, which is larger than the random-versus-spatial gap itself.

4. Whether the predictors can locate a sample tracks the inflation, though we are careful about what
   that means. On three datasets the ordering holds. Two direct manipulations of locatability moved
   the inflation the other way, so we report it as a correlate rather than a demonstrated cause, and
   we say so in the abstract.

The paper also reports several negative results: quantile mapping makes cross-region transfer worse,
a hand-written Weights of Evidence baseline underperforms by 0.229 AUC for reasons other than
violated conditional independence, and spatial leave-pair-out cross-validation, which an earlier
draft of this work named as the better estimator, turns out to agree with the simple one to within
0.0003 on this data.

## Why this journal

The published scope names machine learning and data-driven modelling, mathematical models and their
implementation, and welcomes code and datasets as supplementary material. This is a measurement of
how a standard validation scheme behaves, with the implementation, the experiment log and the
results that failed all public.

The complete pipeline re-runs on a clean machine in about six minutes, a continuous integration
service re-runs it on every commit and fails if the headline number moves below 0.85, and a script
that audits every decimal in the manuscript against the result files is part of that check.

## Preprint

A preprint is archived at https://doi.org/10.5281/zenodo.25000643. The manuscript has not been
submitted elsewhere and is not under consideration by any other journal.

## Data and code

All data are public: the British Columbia geochemical survey, the USGS National Geochemical Survey
and Mineral Resources Data System, HydroRIVERS, UCI Covertype, and California housing. Code, the
complete experiment log including negative results, and a DOI-archived release are at
https://github.com/beici-dev/bc-prospectivity.

Yours sincerely,

beici-dev
Independent researcher
z1215565586@gmail.com
