# Auditing the standard tool: EIS Toolkit and spatial validation

`GispoCoding/eis_toolkit` is the Python library behind the EIS QGIS plugin, developed with the
Geological Survey of Finland. It is the most complete open-source implementation of the mineral
prospectivity workflow, and it covers ground this project does not:

| eis_toolkit module | What it provides | Did this project do it? |
| --- | --- | --- |
| `prediction/weights_of_evidence.py` | Weights of Evidence | no |
| `prediction/fuzzy_overlay.py` | Fuzzy logic overlay | no |
| `prediction/{random_forests,gradient_boosting,logistic_regression,mlp}.py` | The same four learners | partly (GBDT, logistic) |
| `evaluation/plot_prediction_area_curves.py` | Prediction-area (P-A) plots | no (used capture rate instead) |
| `evaluation/plot_rate_curve.py` | Rate curves | no |
| `exploratory_analyses/local_morans_i.py` | Local Moran's I | global only |
| `training_data_tools/class_balancing.py` | Class balancing utilities | class_weight only |

So on the *modelling* side it is more complete than this repository. That is worth saying plainly.

## The one thing it does not do

Every learner accepts:

```python
validation_method: Literal["split", "kfold_cv", "skfold_cv", "loo_cv", "none"] = "split"
```

and the implementation is

```python
split_data = train_test_split(*data, test_size=split_size, random_state=random_state, shuffle=shuffle)
```

**None of the four options is spatial, and the default is a random split.**

There is no way to pass a block identifier, a spatial fold assignment, or a buffered split. The library
does ship `local_morans_i`, so the authors are aware of spatial autocorrelation — it just is not wired
into the validation path.

## What that costs, measured

The same data, same model, same labels, only the split changes:

| Split | AUC | Top-10% capture |
| --- | ---: | ---: |
| EIS default (`train_test_split`) | **0.931** | 74.0% |
| Spatial block CV, 1 degree | **0.881** | 61.8% |

And taking the stronger test — withholding every real deposit within 25 km — the apparent lift falls
from 6.3x (cross-validated) to 3.4x (true holdout).

Moran's I of the target variable is **0.680** (p = 0.001). The correlogram does not reach zero even at
300 km:

| Band | Moran's I |
| ---: | ---: |
| 10 km | +0.666 |
| 50 km | +0.140 |
| 100 km | +0.054 |
| 300 km | +0.010 |

A random split on data with that structure puts spatial neighbours on both sides of the fence. The
result is not wrong arithmetic — it is an answer to a question nobody asked ("how well can this model
reproduce its own neighbourhood?").

## A concrete, small change

The learners already take arrays; the only missing piece is letting the caller supply fold
assignments. Something like:

```python
validation_method: Literal[..., "group_cv"] = "split"
groups: Optional[ArrayLike] = None      # e.g. a spatial block id per training point
```

with

```python
elif validation_method == "group_cv":
    cv = GroupKFold(n_splits=cv_folds).split(X, y, groups)
```

That is roughly twenty lines across four learner modules, and it turns a documented blind spot into a
supported option.

For raster workflows this matters as much as for point data: a randomly sampled training set from a
raster is spatially autocorrelated by construction, which is precisely why the EIS QGIS plugin's
sampling tools exist.

## What I would not change

P-A plots are a better primary metric than AUC for this task, and this repository uses them while this
project did not. Weights of Evidence and fuzzy overlay remain standard practice in the field and were
not implemented here. The toolkit's scope is appropriate; the gap is one option in the validation path.
