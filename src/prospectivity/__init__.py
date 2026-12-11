# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
"""Minimal helpers for spatial prospectivity experiments.

Everything here exists because the same four steps were repeated in every script:
load the geochemistry, build the label mask from distance to occurrences,
run a spatial block CV, and report capture rate rather than accuracy.

The functions are deliberately short. If you disagree with a choice, it should be
easy to see the choice.
"""
from .data import load_samples, load_occurrences, distance_to_nearest
from .features import element_columns, select_one_method_per_element, impute_detection_limits, log_transform
from .evaluate import spatial_folds, run_cv, capture_rate, bootstrap_ci

__all__ = [
    "load_samples", "load_occurrences", "distance_to_nearest",
    "element_columns", "select_one_method_per_element", "impute_detection_limits", "log_transform",
    "spatial_folds", "run_cv", "capture_rate", "bootstrap_ci",
]
