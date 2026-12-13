# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
"""Tests for the number audit itself.

The audit is the repository's gate: CI fails if any decimal in the manuscript does not trace to a
result file. A gate that cannot fail is decoration, so the second test edits a number into a copy of
the manuscript and asserts the audit rejects it.
"""
import importlib.util
import pathlib
import shutil

import docx
import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent


def load_audit():
    spec = importlib.util.spec_from_file_location(
        "audit_numbers", ROOT / "src" / "98_audit_numbers.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_committed_manuscript_passes():
    load_audit().main()


def test_a_hand_edited_number_is_rejected(tmp_path):
    module = load_audit()
    copy = tmp_path / "MANUSCRIPT.docx"
    shutil.copyfile(ROOT / "MANUSCRIPT.docx", copy)
    document = docx.Document(str(copy))
    # 123.4567 is outside the 0-100 range the audit accepts for results, so it cannot be a
    # stored value written in either proportion or percentage form.
    document.add_paragraph("The revised estimate is 123.4567.")
    document.save(str(copy))

    module.DOCX = copy
    with pytest.raises(SystemExit) as raised:
        module.main()
    assert raised.value.code == 1
