# Draft: Cross Validated / GIS StackExchange answer

**Question to answer:** "Why is my random forest AUC so much better in cross-validation than when I apply
it to a new area?" (a question that recurs under several phrasings)

---

Short version: your random folds are putting the same neighbourhood on both sides of the split, and the
size of that effect depends on a choice you probably did not report.

Three numbers, all from public data, all reproducible.

**1. How big is the leak.** Same features, same model, only the split changes:

| Task | Random 5-fold | Spatial block CV |
| --- | ---: | ---: |
| Porphyry Cu, British Columbia (65k stream sediments) | 0.931 | 0.881 |
| UCI Covertype (581k points) | 0.940 | 0.899 |

So roughly four to five AUC points across two unrelated datasets. That is the size of the effect you are
looking at.

**2. The awkward part: "spatial CV" is not one number.** Holding everything fixed and changing only the
block size:

| Covertype block size | Spatial CV AUC |
| ---: | ---: |
| 1,000 rows | 0.933 |
| 5,000 | 0.898 |
| 50,000 | 0.829 |

The inflation goes from 0.007 to 0.111 - a factor of sixteen - and the bootstrap intervals at the two ends
do not overlap. So if someone tells you "use spatial cross-validation", the number you get back still
depends on a design choice.

**3. How to pick the block size.** Measure the autocorrelation range first. A correlogram of your target
(or of a key predictor) tells you the distance at which observations stop being redundant. Set the block
size from that, report both numbers, and show the curve rather than a single point.

Concretely in Python:

```python
from libpysal.weights import KNN
from esda.moran import Moran

w = KNN.from_array(coords_km, k=8)
w.transform = "r"
print(Moran(y, w, permutations=999).I)     # how strong is the dependence
```

then blocks sized from the range, and `GroupKFold` with a block id per row.

Two things worth knowing that are easy to get wrong:

- **Residual autocorrelation is not a validity check.** Random CV can leave *whiter* residuals than
  spatial CV, because the model has absorbed the spatial signal into its predictions. Low residual
  autocorrelation can be a symptom of leakage, not a sign of health.
- **Detection limits (in geochemistry) are model-dependent.** Trees are rank-invariant and unaffected;
  a logistic regression on the same data lost 0.031 AUC depending on how below-detection values were
  handled.

And if you can withhold entire target areas rather than just blocking, do that too - on the geochemistry
data it cost twice as much as the split choice.

Code and data for all of the above: https://github.com/beici-dev/bc-prospectivity
