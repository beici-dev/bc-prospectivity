# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
"""Check that every decimal in the manuscript traces to a result file.

    python src/98_audit_numbers.py

Reads MANUSCRIPT.docx, extracts every number with two or more decimal places from the body text and the
tables, and asks whether that number appears in out/*.csv or out/*.json. Section headings, DOIs, URLs,
table and figure references are stripped first, because they look like decimals but are not results.

Numbers that are legitimately derived rather than stored - a ratio computed in prose - go in
audit-allowlist.txt with a reason on the same line.

Exits non-zero if anything is unexplained, so CI fails on a hand-edited number.
"""
import re
import sys
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "out"
DOCX = ROOT / "MANUSCRIPT.docx"
ALLOW = ROOT / "audit-allowlist.txt"


def known_values():
    """Every float that appears in a result file, at 2, 3 and 4 decimal places."""
    known = set()

    def add(v):
        try:
            f = float(v)
        except (TypeError, ValueError):
            return
        # results are stored either as proportions or as percentages, and the manuscript writes
        # both, so each stored value is registered in both forms. Without this a stored 0.262 never
        # matches a written 26.2, and the audit silently skips every percentage it should be checking.
        if 0.0 <= f <= 100.0:
            for d in (1, 2, 3, 4):
                known.add(round(f, d))
                known.add(round(f * 100.0, d))

    for p in OUT.glob("*.csv"):
        try:
            import pandas as pd
            df = pd.read_csv(p)
        except Exception:
            continue
        for c in df.columns:
            if df[c].dtype.kind in "fi":
                for v in df[c].dropna().unique():
                    add(v)

    for p in OUT.glob("*.json"):
        try:
            text = p.read_text(encoding="utf-8")
        except Exception:
            continue
        for m in re.finditer(r"(\d+\.\d+)", text):
            add(m.group(1))

    if ALLOW.exists():
        for line in ALLOW.read_text(encoding="utf-8").splitlines():
            line = line.split("#")[0].strip()
            if line:
                add(line)
    return known


def manuscript_text():
    from docx import Document
    d = Document(DOCX)
    parts = []
    for p in d.paragraphs:
        style = p.style.name if p.style else ""
        # headings carry section numbers like 4.12, which are not results
        if style.startswith("Heading"):
            continue
        parts.append(p.text)
    for t in d.tables:
        for row in t.rows:
            for cell in row.cells:
                parts.append(cell.text)
    return "\n".join(parts)


def strip_non_results(text):
    text = re.sub(r"https?://\S+", " ", text)              # URLs
    text = re.sub(r"10\.\d{4,}/\S+", " ", text)          # DOIs
    text = re.sub(r"\bSection \d+(\.\d+)*", " ", text)    # cross-references
    text = re.sub(r"\b(Table|Figure) \d+", " ", text)
    return text


def main():
    if not DOCX.exists():
        sys.exit(f"{DOCX.name} not found; run the build first")
    known = known_values()
    body = strip_non_results(manuscript_text())
    found = re.findall(r"(?<![\d.])(\d+\.\d{1,4})(?![\d])", body)
    uniq = sorted(set(found), key=float)
    unknown = [n for n in uniq
               if not any(round(float(n), d) in known for d in (2, 3, 4))]

    print(f"distinct decimals in the manuscript: {len(uniq)}")
    print(f"traced to a result file:             {len(uniq) - len(unknown)}")
    print(f"unexplained:                         {len(unknown)}")
    if unknown:
        print()
        for u in unknown:
            i = body.find(u)
            ctx = body[max(0, i - 55):i + 12].replace("\n", " ")
            print(f"  {u:>8}  ...{ctx}")
        print()
        print("Add each to audit-allowlist.txt with a reason, or fix the number.")
        sys.exit(1)
    print("\nEvery number traces to a result file.")


if __name__ == "__main__":
    main()
