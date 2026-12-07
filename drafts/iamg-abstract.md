# Draft: IAMG 2027 conference abstract

**Title:** Spatial cross-validation is a family of numbers: the block size decides the score

**Authors:** [Full name], Independent researcher

**Abstract (≤300 words):**

Random cross-validation overstates the skill of models trained on spatially autocorrelated data, and this
is now widely recognised. The usual remedy is to say that spatial cross-validation should be reported
instead. We show that this remedy is incomplete, because the spatial cross-validation score is itself a
free parameter.

Using two unrelated tasks with fully public data - mineral prospectivity from 65,008 stream-sediment
samples and 15,142 mineral occurrences in British Columbia, and the UCI Covertype benchmark with 581,012
points - we measure the inflation produced by random splitting: 0.050 and 0.041 AUC respectively.

We then hold data, features and model fixed and vary only the block size. On Covertype the measured
inflation ranges from 0.007 at 1,000-row blocks to 0.111 at 50,000-row blocks, a factor of sixteen, with
non-overlapping bootstrap intervals at the two ends (+0.0413 [+0.0347, +0.0484] against +0.1107
[+0.0886, +0.1437]). The British Columbia case shows the same shape over 0.5 to 3 degrees.

A further loss is available by withholding targets rather than samples: excluding strata within 25 km of
all 195 known ore-grade deposits reduces the apparent enrichment from 6.3x to 3.4x, roughly half the
reported skill and larger than the random-versus-spatial gap itself.

Finally, we ask what actually produces the inflation. Across six synthetic experiments with twenty seeds
each, spatially autocorrelated predictors alone produce no inflation (-0.003 to +0.001) when the label is
fully determined by the predictors. The effect appears only when predictors encode location while leaving
part of the label's spatial structure unexplained, in which case it is reliable in eighty of eighty runs.

The practical recommendation is to derive the block size from a measured autocorrelation range, report
the curve rather than a point, and report precision against the base rate rather than AUC alone.

**Preferred format:** oral, or poster.
