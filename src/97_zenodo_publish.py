# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
"""Zenodo 发布脚本 —— 等 Zenodo 的 DOI 服务恢复后运行。

    python src/97_zenodo_publish.py

它会：预留 DOI -> 发布记录 -> 打印 DOI。
失败会说明原因，不会重复发布。
"""
import json, pathlib, urllib.request, time, sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
TOK = (ROOT/"out"/"zenodo_token.txt").read_text().strip()
REC = "24957104"
BASE = f"https://zenodo.org/api/records/{REC}/draft"
H = {"Authorization": f"Bearer {TOK}", "Content-Type": "application/json"}

def call(method="GET", data=None, url=None):
    u = url or BASE
    req = urllib.request.Request(u, method=method, headers=H,
                                 data=json.dumps(data).encode() if data else None)
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            t = r.read()
            return (json.loads(t) if t else {}), r.status
    except urllib.error.HTTPError as e:
        return {"error": e.read().decode()[:400]}, e.code

d, _ = call()
if d.get("status") == "published" or d.get("doi"):
    print("已经发布:", d.get("doi")); sys.exit(0)

md = d["metadata"]
base = {
    "title": md["title"],
    "publication_date": md["publication_date"],
    "description": md["description"],
    "creators": md.get("creators") or [{"person_or_org": {"type": "personal", "family_name": "beici-dev", "name": "beici-dev"}}],
    "resource_type": {"id": "publication-preprint"},
    "rights": [{"id": "cc-by-4.0"}],
}
r, c = call("PUT", {"metadata": base, "pids": {"doi": {"provider": "zenodo"}}})
if c != 200:
    print("DOI 预留失败", c, (r.get("error") or "")[:200])
    print("Zenodo 的服务端 DOI 铸造仍未恢复，稍后再试。")
    sys.exit(1)
print("DOI 已预留:", r.get("pids"))

p, pc = call("POST", {}, url=f"https://zenodo.org/api/records/{REC}/draft/actions/publish")
print("发布:", pc)
if pc in (200, 201):
    print("DOI:", p.get("doi"))
    print("链接:", p.get("links", {}).get("self_html"))
else:
    print("发布失败:", (p.get("error") or "")[:300])
