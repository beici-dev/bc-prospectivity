# AGENTS.md

Instructions for anyone working in this repository, human or model.

## What this is

Porphyry-Cu prospectivity from 65,008 British Columbia stream-sediment samples, and the measurement of how much a random cross-validation split overstates it.

## Run it

```
.venv\Scripts\python.exe src/00_download.py      # fetch the public data once
.venv\Scripts\python.exe src/01_profile.py        # column profile -> out/column_profile.csv
.venv\Scripts\python.exe src/04_baseline.py       # the headline AUC comparison
.venv\Scripts\python.exe src/98_audit_numbers.py  # every decimal in the manuscript against a result file
```

**Verify before you claim a change works:** `.venv\Scripts\python.exe src/98_audit_numbers.py` must print 'Every number traces to a result file.'

## Rules

- Public data only. Nothing in this repository needs an account.
- Every number in MANUSCRIPT.docx must exist in out/. The audit enforces it.
- The manuscript is 24 pages and under review; changing it changes the submitted artefact.
- run_factorial.py is the failed first attempt and is kept deliberately. Do not delete it.

## Do not

- Do not regenerate MANUSCRIPT.docx without re-running the audit afterwards.
- Do not add a result to a table without writing it to out/ first.

## Licence

Apache-2.0 — copyright beici-dev.
