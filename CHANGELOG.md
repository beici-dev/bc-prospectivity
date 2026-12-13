# Changelog

Version numbers track the archived snapshots from v1.1.0 onward. Earlier tags were assigned
before the archive existed and are kept for the record rather than renamed.

## 1.1.0 — 2026-12-14

- Tag `v0.4.0` created at `91a200d`, the commit archived as DOI 10.5281/zenodo.25074702
  on 2026-12-11. The tag records which code the DOI points at.
- Version markers now agree: the tag `v1.0.0` (2026-12-08) predates the v0.4.0 archive
  (2026-12-11); from v1.1.0 onward, tags track archives.
- The number audit is tested: `tests/test_audit_numbers.py` asserts that the committed
  manuscript passes and that a hand-edited decimal is rejected with a non-zero exit.

## 1.0.0 — 2026-12-08

- First release tag, published before the first Zenodo archive. Superseded by v1.1.0.
