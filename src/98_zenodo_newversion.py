# SPDX-License-Identifier: Apache-2.0
"""Create and publish a new Zenodo version of this record.

    python src/98_zenodo_newversion.py draft
    python src/98_zenodo_newversion.py publish

The token is read from ZENODO_TOKEN and is never printed or written.
`draft` creates the new-version draft and records its id and reserved DOI in a state file
outside the repository. `publish` updates metadata, replaces the draft files with the ZIP built
from the tag, publishes, and prints the report.
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import sys

import requests

ROOT = pathlib.Path(__file__).resolve().parent.parent
NAME = "geo"
RECORD_ID = "25074702"
CONCEPT_DOI = "10.5281/zenodo.25000642"
NEW_VERSION = "1.1.1"
TAG = "v1.1.1"
REPO_URL = "https://github.com/beici-dev/bc-prospectivity"
TITLE = "Three inflations in spatial machine learning, measured on three public spatial tasks"
DESCRIPTION = (
    "Random cross-validation overstates the skill of a spatially autocorrelated model. On 65,008 "
    "stream-sediment samples from British Columbia, replacing a random split with 1-degree spatial "
    "blocks moves AUC from 0.922 to 0.876; withholding every sample within 25 km of all 195 known "
    "deposits drops top-10% capture from 62.7% to 34.2%. Covertype gives 0.940 to 0.899, and a "
    "California housing ablation separates locatability from predictor autocorrelation. Version 1.1.1 "
    "corrects the headline baseline, which had been computed before the feature file was finalised "
    "(0.922 to 0.876, not 0.931 to 0.881), adds result files for locatability, residual "
    "autocorrelation, strict-label training and harmonisation, defines the estimand, and states the "
    "positive-unlabeled limitation. Every number in the manuscript is bound to a result file (230/230)."
)
ZIP_NAME = "bc-prospectivity.zip"
ZIP_PATH = pathlib.Path(r"D:\Temp\opencode\release\bc-prospectivity.zip")
EXTRA_FILES = []
STATE = pathlib.Path(r"D:\Temp\opencode\zenodo_state_geo.json")
API = "https://zenodo.org/api"
TODAY = "2026-12-14"


def headers() -> dict:
    tok = os.environ.get("ZENODO_TOKEN", "")
    if not tok:
        sys.exit("ZENODO_TOKEN is not set")
    return {"Authorization": f"Bearer {tok}"}


def check(r: requests.Response, what: str) -> dict:
    if not (200 <= r.status_code < 300):
        print(f"ERROR {what}: HTTP {r.status_code}")
        print(r.text[:800])
        sys.exit(1)
    try:
        return r.json() if r.text else {}
    except ValueError:
        return {}


def load_state() -> dict:
    if not STATE.exists():
        sys.exit(f"no state file {STATE}; run draft first")
    return json.loads(STATE.read_text(encoding="utf-8"))


def draft() -> None:
    h = headers()
    r = requests.post(f"{API}/deposit/depositions/{RECORD_ID}/actions/newversion",
                      headers=h, timeout=60)
    j = check(r, "newversion")
    links = j.get("links", {})
    url = links.get("new_draft") or links.get("latest_draft") or links.get("self")
    if not url:
        print("no new_draft link in response keys:", list(links))
        sys.exit(1)
    draft_id = url.rstrip("/").split("/")[-1]
    d = check(requests.get(f"{API}/deposit/depositions/{draft_id}", headers=h, timeout=60),
              "get draft")
    md = d.get("metadata", {})
    pr = md.get("prereserve_doi") or {}
    doi = pr.get("doi") if isinstance(pr, dict) else None
    state = {"draft_id": str(draft_id), "reserved_doi": doi, "record_id": RECORD_ID,
             "version": NEW_VERSION, "tag": TAG}
    STATE.write_text(json.dumps(state, indent=2), encoding="utf-8")
    print(json.dumps(state, indent=2))
    print("draft metadata keys:", sorted(md.keys()))
    print("draft files:", [(f.get("id"), f.get("filename")) for f in d.get("files", [])])


def publish() -> None:
    h = headers()
    state = load_state()
    draft_id = state["draft_id"]
    base = f"{API}/deposit/depositions/{draft_id}"

    d = check(requests.get(base, headers=h, timeout=60), "get draft")
    md = d.get("metadata", {})

    # Keep the fields the deposit already had; replace the ones this release changes.
    keep = ["creators", "keywords", "license", "access_right", "upload_type", "publication_type",
            "language", "notes", "communities", "contributors", "subjects"]
    meta = {k: md[k] for k in keep if k in md and md[k] not in (None, [], "")}
    meta.update({
        "title": TITLE,
        "description": DESCRIPTION,
        "version": NEW_VERSION,
        "publication_date": TODAY,
        "related_identifiers": [{
            "identifier": f"{REPO_URL}/tree/{TAG}",
            "relation": "isSupplementTo",
            "scheme": "url",
            "resource_type": "software",
        }],
    })
    meta.setdefault("upload_type", "publication")
    meta.setdefault("publication_type", "preprint")

    check(requests.put(base, headers=h, json={"metadata": meta}, timeout=60), "update metadata")

    files = check(requests.get(f"{base}/files", headers=h, timeout=60), "list files")
    for f in files:
        fid = f.get("id")
        check(requests.delete(f"{base}/files/{fid}", headers=h, timeout=60), f"delete file {fid}")

    uploads = [(ZIP_NAME, ZIP_PATH)] + EXTRA_FILES
    report_files = []
    for name, path in uploads:
        if not path.exists():
            sys.exit(f"missing upload {path}")
        data = path.read_bytes()
        r = requests.post(f"{base}/files", headers=h,
                          data={"name": name},
                          files={"file": (name, data)}, timeout=300)
        check(r, f"upload {name}")
        report_files.append({
            "name": name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()
        })
        print(f"uploaded {name}: {len(data)} bytes sha256 {report_files[-1]['sha256']}")

    pub = check(requests.post(f"{base}/actions/publish", headers=h, timeout=120), "publish")
    record_id = str(pub.get("record_id") or pub.get("id") or draft_id)
    rec = check(requests.get(f"{API}/records/{record_id}", timeout=60), "get published record")
    doi = rec.get("doi") or state.get("reserved_doi")
    state.update({"published": True, "record_id": record_id, "doi": doi,
                  "files": report_files, "url": f"https://zenodo.org/records/{record_id}"})
    STATE.write_text(json.dumps(state, indent=2), encoding="utf-8")
    print(json.dumps(state, indent=2))


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "draft":
        draft()
    elif mode == "publish":
        publish()
    else:
        sys.exit("usage: 98_zenodo_newversion.py draft|publish")
