---
title: Three holdouts on a public geochemical survey
authors: beici-dev
---

## Abstract

Cross-validation with randomly drawn folds is the default way to report the skill of a spatial
classifier, and on autocorrelated data it overstates that skill. On {{dataset.samples}} stream-sediment
samples from {{dataset.name}}, holding out contiguous 1-degree blocks instead of random folds moves
AUC from {{auc.correct_random:.3f}} to {{auc.correct_spatial:.3f}}, with a bootstrap interval on the
blocked score of [{{interval.auc.lo:.3f}}, {{interval.auc.hi:.3f}}]. Blocked validation is itself
optimistic: withholding every sample within 25 km of all {{dataset.deposits}} known deposits drops
top-10 percent capture from {{holdout.in_region.capture:.1%}} percent to
{{holdout.unseen.capture:.1%}} percent, an interval of
[{{holdout.unseen.ci_low:.1%}}, {{holdout.unseen.ci_high:.1%}}] on {{holdout.unseen.samples}} withheld
deposits, and apparent lift from {{holdout.in_region.lift:.1f}}x to {{holdout.unseen.lift:.1f}}x.

## Method

One model, one feature set, three evaluations. A random 5-fold split gives AUC
{{auc.correct_random:.3f}}. Grouped folds on 1-degree blocks give {{auc.correct_spatial:.3f}}; the
same protocol on 0.5-degree blocks gives {{block.0_5.auc:.3f}} over {{block.0_5.n_blocks}} blocks and
on 3-degree blocks {{block.3.auc:.3f}} over {{block.3.n_blocks}} blocks. With every training sample
within 25 km of a known deposit withheld, AUC on the {{dataset.holdout_samples}} withheld deposit
samples is {{holdout.auc:.3f}}, and the median withheld deposit sits at the
{{holdout.median_percentile:.1f}}th percentile of the predicted surface.

The Moran correlogram of the out-of-fold residual falls to one twentieth of its 10 km value at
{{residual.range_km:.1f}} km, which is the scale at which the block size begins to matter.

## The score is a family of numbers

Changing only the block size on the same data and the same model moves AUC from
{{block.0_5.auc:.3f}} at 0.5 degrees to {{block.3.auc:.3f}} at 3 degrees. On the Covertype task the
effect is larger: a gap of {{covertype.gap_at_1k:.4f}} at {{covertype.rows_at_1k}} rows per block
against {{covertype.gap_at_50k:.4f}} at {{covertype.rows_at_50k}}, on a random-split baseline of
{{covertype.random_auc:.3f}}.

## What the correlation is

Locatability, the accuracy of predicting a spatial cell from the model's own predictors, is
{{locatability.covertype.ratio:.1f}} times chance on Covertype, where the inflation is
{{locatability.covertype.inflation:.4f}}, and {{locatability.california.ratio:.1f}} times chance on
California, where it is {{locatability.california.inflation:.4f}}. Chance itself is
{{locatability.covertype.chance:.2f}} on the Covertype grid.

This is a correlate, not a demonstrated cause. Two direct manipulations of the feature set moved the
inflation the other way, so the honest statement is that locatability tracks the inflation without
establishing why.

The index also depends on the grid used to define a position: it is a ratio of cell-classification
accuracy to chance, and both change with the binning. It is therefore comparable within one study at
one grid, and not comparable across studies that used different grids, which is the form in which it
is usually quoted.

## Across deposit families

The same method on six deposit families gives AUC {{families.Porphyry Cu.auc:.3f}} for porphyry Cu
and {{families.Magmatic Ni-Cu-PGE.auc:.3f}} for magmatic Ni-Cu-PGE, so the method's difficulty is
scale dependent rather than uniform.

## How many positives are enough

With negatives held fixed, AUC rises from {{learning.60:.3f}} at 60 positives to
{{learning.900:.3f}} at 900.