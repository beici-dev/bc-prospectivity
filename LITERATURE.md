# Related work, and where this project sits

## The closest published comparison

Santibañez-Leal (2026), *ProspectMap: The Two Ways a Mineral Prospectivity Map Lies*, Zenodo,
[10.5281/zenodo.21519008](https://doi.org/10.5281/zenodo.21519008). Open tool:
[CAOS_ProspectMap](https://github.com/fsantibanezleal/CAOS_ProspectMap) (MIT).

They quantify two inflations on the US Midcontinent Mississippi-Valley-type Zn-Pb belt (Lawley et al.
2022 data) plus ten synthetic terranes:

1. **Evaluation inflation** — reporting AUC under random rather than spatial cross-validation.
   WoE 0.72 → 0.64 (gap 0.087, the largest case); a learned MLP 0.98 → 0.95.
2. **Modelling inflation** — WoE assumes conditional independence, reports large contrasts that look
   decisive, but every layer's studentized contrast falls below the 95% threshold there.

Their honest conclusion: on spatial CV the learned classifier (0.946) substantially beats WoE (0.732).

## Side-by-side

| Method | Random CV | Spatial CV | Inflation |
| --- | ---: | ---: | ---: |
| WoE, this project (porphyry Cu, BC) | 0.702 | 0.659 | +0.043 |
| GBDT, this project | 0.943 | 0.888 | +0.055 |
| WoE, ProspectMap (MVT Zn-Pb, US Midcontinent) | 0.72 | 0.64 | +0.087 |
| MLP, ProspectMap | 0.98 | 0.95 | +0.030 |

| Quantity | ProspectMap | This project |
| --- | --- | --- |
| Learned vs WoE under spatial CV | 0.946 vs 0.732 (**+0.214**) | 0.888 vs 0.659 (**+0.229**) |
| What causes the WoE deficit | conditional-independence violation | **tested: not collinearity** |

**Two independent studies, different deposit types, different countries, different implementations,
and the absolute AUCs land within 0.02–0.06 of each other** (WoE 0.702 vs 0.72 random, 0.659 vs 0.64
spatial; learned model 0.943 vs 0.98 random, 0.888 vs 0.95 spatial). That is external validation of
both, and it means the +0.21 / +0.23 advantage of a learned classifier over WoE is a property of the
problem rather than of either implementation.

The inflation magnitudes differ (0.043 vs 0.087 for WoE, 0.055 vs 0.030 for the learned model), which
is expected: the size of the leak depends on the autocorrelation range relative to the block size, and
that range is a property of the belt, not of the method.

The agreement on the last row is the interesting one. Two different deposit types, two different
countries, two different implementations, and the machine-learning advantage lands at +0.21 and +0.23.
That margin is not an artefact of one study.

## Where this project departs from it

### The second inflation, tested rather than assumed

ProspectMap attributes the WoE deficit to violated conditional independence and supports this with
studentized contrasts that fail their own error bars. Both observations are about the same thing: the
weights are not trustworthy.

I tested the mechanism directly by changing only the collinearity. Feeding WoE 60 correlated element
layers versus 8 curated, geologically motivated, less correlated ones (mean |correlation| 0.237 vs
0.231 — about the same, but far fewer pairs):

| Layers | WoE AUC | GBDT AUC |
| --- | ---: | ---: |
| 60 | 0.659 | 0.888 |
| 8 curated | **0.643** | 0.780 |

**Reducing redundancy made WoE slightly worse, not better.** So on this dataset the deficit is not
driven by collinearity between layers. The candidate explanation that survives is the functional form:
WoE is additive in log-odds and cannot represent interactions ("high Cu *and* high Mo" scores the same
as "high Cu, low Mo"), and equal-frequency binning flattens the extreme values that matter most.

This does not contradict ProspectMap — their contrasts genuinely fail their error bars — but it does
mean the *causal story* attached to the second inflation is not the whole story. Two mechanisms
produce statistic-like weights that do not earn their keep, and collinearity is only one of them.

### A third inflation they do not measure

ProspectMap stops at spatial CV as "the honest number". It is more honest than random CV, but on this
dataset it is still not honest enough.

Withholding **everything within 25 km of all 195 real deposits** and re-training:

| Evaluation | Top-10% capture | Lift over random |
| --- | ---: | ---: |
| In-region spatial CV | 62.7% | **6.3×** |
| True holdout, deposits unseen | 34.2% | **3.4×** |

Spatial cross-validation overstates prospective skill by roughly a factor of two. The 0.05 AUC gap
between random and spatial CV is smaller than the gap between spatial CV and a real holdout. If the
paper's argument is "report the honest number", the honest number is the holdout, not the blocked CV.

### Two things that make transferability deposit-type-dependent

Neither is visible when a single deposit type is studied:

| Family | In-province AUC | Cross-country AUC |
| --- | ---: | ---: |
| Porphyry Cu | 0.855 | 0.796 |
| Epithermal Au-Ag | 0.701 | 0.625 |
| Skarn | 0.672 | 0.613 |
| VMS | 0.471 | 0.509 |

And the element harmonisation required to compare two surveys is **not deposit-type-neutral**:

| Family | 12 harmonised elements | All 60 | Cost of harmonisation |
| --- | ---: | ---: | ---: |
| **Epithermal** | **0.671** | **0.789** | **−0.118** |
| VMS | 0.542 | 0.569 | −0.027 |
| Porphyry Cu | 0.844 | 0.867 | −0.023 |

A ranking of transferability computed on one shared feature set silently penalises the families whose
pathfinders were discarded.

## Methodological debt acknowledged

- **Spatial leave-pair-out cross-validation** (see the spatial-statistics literature) corrects both the
  pooling bias of leave-one-out and the autocorrelation bias, and is a better estimator than the block
  CV used here. Block CV removes autocorrelation leakage but does not address pooling bias.
- **P-A (prediction-area) plots** are the conventional prospectivity metric and `eis_toolkit` implements
  them; this project used capture rate, which is the same idea under a different name but is not the
  field's standard presentation.
- The **WoE baseline here is a plain implementation** (equal-frequency bins, Laplace smoothing). Fuzzy
  or regularised variants would score higher, which would shrink the +0.229 margin.

## References

- Santibañez-Leal, F. (2026). *ProspectMap: The Two Ways a Mineral Prospectivity Map Lies, Quantified
  on the Real US Mississippi-Valley-Type Belt*. Zenodo. doi:10.5281/zenodo.21519008
- Lawley, C. J. M. et al. (2022). Geochemical and mineralogical data for the US Midcontinent. *Ore
  Geology Reviews*. doi:10.1016/j.oregeorev.2021.104635
- Bonham-Carter, G. F. (1994). *Geographic Information Systems for Geoscientists: Modelling with GIS*.
- Agterberg, F. P. & Cheng, Q. (2002). Conditional independence test for Weights-of-Evidence modeling.
- Roberts, D. R. et al. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical,
  or phylogenetic structure. *Ecography*.
- Rodriguez-Galiano, V. et al. (2015). Machine learning predictive models for mineral prospectivity.
- GispoCoding / Geological Survey of Finland. *eis_toolkit* — https://github.com/GispoCoding/eis_toolkit

---

## Three domains, not one

Since the first version of this note the work acquired a third dataset, and it changes what can be
claimed. Santibanez-Leal's tool measures its two inflations on one belt. This project now measures the
same quantity on:

| Domain | Random CV | Spatial CV | Inflation |
| --- | ---: | ---: | ---: |
| Porphyry Cu, British Columbia | 0.931 | 0.881 | +0.050 |
| UCI Covertype, forest | 0.940 | 0.899 | +0.041 |
| California housing, house value | 0.968 | 0.927 | +0.041 |

Three unrelated fields, one number. That is the strongest evidence available that the inflation is a
property of the evaluation design rather than of any one application.

**And the mechanism is testable.** On the California data, withholding the two coordinate columns and
changing nothing else drops the inflation from 0.041 to 0.005. Autocorrelated predictors are not
sufficient; the model has to be able to tell where it is. ProspectMap's report attributes its second
inflation to violated conditional independence, which on this project's data did not reproduce (see the
Weights of Evidence comparison above). Both findings point the same way: the cause is more specific than
"the assumptions are violated", and the specific cause is worth naming.

## An estimator that turned out not to matter

The earlier version of this note listed spatial leave-pair-out cross-validation as a better estimator
that had not been implemented. It has now been implemented: 300 test points, each predicted by a model
trained on everything more than 25 km away, with the AUC restricted to pairs of test points that are
themselves more than 25 km apart.

| Estimator | AUC |
| --- | ---: |
| Spatial block CV, 1 degree | 0.8673 |
| Pooled leave-one-out predictions | 0.8722 |
| SLPO, mutually distant pairs | 0.8725 |

The pooling bias is **-0.0003**. The elaborate estimator and the cheap one agree; block CV sits lower
because it discards data during training, not because of pooling.

This is worth reporting precisely because it is a negative result about a method the literature
recommends. SLPO is not wrong - on differently structured data it would matter - but on this one it buys
nothing, and citing it as the better choice without measuring the difference would have been an appeal to
authority.
