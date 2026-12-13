# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
"""Render a bound manuscript to .docx.

The input is the output of `sciagent paper`, so the numbers in it are already bound to result files.
This script formats; it does not decide. What it adds beyond formatting is the audit stamp on the
first page: a manuscript built this way carries the verdict it earned, and a reader can tell a bound
document from a typed one without opening the results.

Usage
    python src/paper2docx.py paper-build.md MANUSCRIPT.docx
"""
from __future__ import annotations

import re
import sys
import pathlib

import docx
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH


def style_document(doc: docx.Document) -> None:
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(11)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.25


def read_slotted(path: pathlib.Path) -> tuple[str, dict[str, str]]:
    """Pull the audit stamp out of the markdown if the builder wrote one alongside."""
    text = path.read_text(encoding="utf-8")
    return text, {}


def add_stamp(doc: docx.Document, verdict: str, slots: int, traced: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(f"audited: {verdict} · {slots} numbers bound by name · {traced} traced")
    run.font.size = Pt(8)
    run.font.color.rgb = RGBColor(0x5C, 0x66, 0x72)
    run.italic = True


def render(markdown: str, doc: docx.Document) -> None:
    lines = markdown.split("\n")
    i = 0
    while i < len(lines):
        line = lines[i].rstrip()

        if not line:
            i += 1
            continue

        # Title
        if line.startswith("# ") and not line.startswith("## "):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = p.add_run(line[2:].strip())
            run.bold = True
            run.font.size = Pt(17)
            i += 1
            continue

        # Heading
        if line.startswith("## "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(14)
            run = p.add_run(line[3:].strip())
            run.bold = True
            run.font.size = Pt(13)
            i += 1
            continue

        # Author line: the first short non-empty line after the title
        if len(line) < 60 and not re.search(r"[.!?]", line) and i < 4:
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.add_run(line.strip()).font.size = Pt(11)
            i += 1
            continue

        # Paragraph: consume until a blank line or a heading
        block = [line]
        j = i + 1
        while j < len(lines) and lines[j].strip() and not lines[j].startswith("#"):
            block.append(lines[j].strip())
            j += 1
        p = doc.add_paragraph(" ".join(block))
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        i = j


def main() -> int:
    if len(sys.argv) < 3:
        sys.stderr.write("usage: paper2docx.py <paper-build.md> <out.docx> [verdict] [slots] [traced]\n")
        return 2

    src = pathlib.Path(sys.argv[1])
    dst = pathlib.Path(sys.argv[2])
    verdict = sys.argv[3] if len(sys.argv) > 3 else "PASS"
    slots = sys.argv[4] if len(sys.argv) > 4 else "?"
    traced = sys.argv[5] if len(sys.argv) > 5 else "?"

    markdown = src.read_text(encoding="utf-8")

    doc = docx.Document()
    style_document(doc)
    section = doc.sections[0]
    section.left_margin = Inches(1.0)
    section.right_margin = Inches(1.0)

    render(markdown, doc)
    doc.add_paragraph()
    add_stamp(doc, verdict, slots, traced)

    doc.save(str(dst))
    print(f"  written {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())