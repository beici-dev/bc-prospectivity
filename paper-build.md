# Brief: three holdouts on a public geochemical survey

> Companion 4-page brief to *Three inflations in spatial machine learning, measured on three public spatial tasks* (v1.1.0, 10.5281/zenodo.25074702).
> Not a standalone publication; cite the manuscript above.

beici-dev

## Abstract

Cross-validation with randomly drawn folds is the default way to report the skill of a spatial
classifier, and on autocorrelated data it overstates that skill. On 65008 stream-sediment
samples from British Columbia stream sediment, holding out contiguous 1-degree blocks instead of random folds moves
AUC from 0.917 to 0.877, with a bootstrap interval on the
blocked score of [0.847, 0.902]. Blocked validation is itself
optimistic: withholding every sample within 25 km of all 195 known deposits drops
top-10 percent capture from 62.7 percent to
34.2 percent, an interval of
[26.2, 43.2] on 117 withheld
deposits, and apparent lift from 6.3x to 3.4x.

## Method

One model, one feature set, three evaluations. A random 5-fold split gives AUC
0.917. Grouped folds on 1-degree blocks give 0.877; the
same protocol on 0.5-degree blocks gives 0.895 over 418 blocks and
on 3-degree blocks 0.846 over 20 blocks. With every training sample
within 25 km of a known deposit withheld, AUC on the 117 withheld deposit
samples is 0.856, and the median withheld deposit sits at the
15.5th percentile of the predicted surface.

The Moran correlogram of the out-of-fold residual falls to one twentieth of its 10 km value at
140.1 km, which is the scale at which the block size begins to matter.

## The score is a family of numbers

Changing only the block size on the same data and the same model moves AUC from
0.895 at 0.5 degrees to 0.846 at 3 degrees. On the Covertype task the
effect is larger: a gap of 0.0067 at 1000 rows per block
against 0.1107 at 50000, on a random-split baseline of
0.940.

## What the correlation is

Locatability, the accuracy of predicting a spatial cell from the model's own predictors, is
22.5 times chance on Covertype, where the inflation is
0.0388, and 3.8 times chance on
California, where it is 0.0053. Chance itself is
0.04 on the Covertype grid.

This is a correlate, not a demonstrated cause. Two direct manipulations of the feature set moved the
inflation the other way, so the honest statement is that locatability tracks the inflation without
establishing why.

The index also depends on the grid used to define a position: it is a ratio of cell-classification
accuracy to chance, and both change with the binning. It is therefore comparable within one study at
one grid, and not comparable across studies that used different grids, which is the form in which it
is usually quoted.

## Across deposit families

The same method on six deposit families gives AUC 0.876 for porphyry Cu
and 0.619 for magmatic Ni-Cu-PGE, so the method's difficulty is
scale dependent rather than uniform.

## How many positives are enough

With negatives held fixed, AUC rises from 0.606 at 60 positives to
0.868 at 900.
