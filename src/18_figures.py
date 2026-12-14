# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
"""Compatibility entry point: Figure 3 is now drawn by 18_figures_v2.py."""
import pathlib
import runpy

runpy.run_path(str(pathlib.Path(__file__).with_name("18_figures_v2.py")), run_name="__main__")
