# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
import io, sys, re, collections
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
import pandas as pd, numpy as np

import pathlib
ROOT = pathlib.Path(__file__).resolve().parent.parent
(ROOT / "out").mkdir(exist_ok=True)
(ROOT / "data").mkdir(exist_ok=True)
DATA = ROOT / "data"
OUT  = ROOT / "out"
OUT.mkdir(exist_ok=True)

df = pd.read_parquet(str(ROOT / "data" / "litho.parquet"))
print("形状:", df.shape)

# 坐标检查
ll = df[["LAT","LONG"]].dropna()
print(f"\n坐标: LAT {ll.LAT.min():.2f}~{ll.LAT.max():.2f}   LONG {ll.LONG.min():.2f}~{ll.LONG.max():.2f}")
print("样本类型 TYPE2 分布:")
print(df["TYPE2"].value_counts().head(8).to_string())

# 分析列
ana = [c for c in df.columns if re.match(r"^[A-Za-z]{1,3}_(ICP|INA|AAS|FA|NAD|ISE|GRV|LIF)_", c)]
print(f"\n分析列: {len(ana)}")

rows = []
for c in ana:
    s = df[c]
    v = pd.to_numeric(s, errors="coerce")
    n = v.notna().sum()
    neg = (v < 0).sum()
    pos = v[v >= 0]
    dl = v[v < 0].abs().min() if neg else np.nan
    rows.append(dict(col=c, n=int(n), cens=int(neg),
                     pct=100.0*neg/max(n,1), dl=dl,
                     med=pos.median() if len(pos) else np.nan))
prof = pd.DataFrame(rows)

# 元素-方法 矩阵
prof["elem"] = prof.col.str.split("_").str[0]
prof["meth"] = prof.col.str.split("_").str[1]
multi = prof.groupby("elem").meth.nunique()
print(f"\n元素数: {prof.elem.nunique()}   被多方法测的元素: {(multi>1).sum()}")
print("  例:", ", ".join(f"{e}({n}种)" for e, n in multi[multi>1].head(12).items()))

print("\n=== 未检出率最高的 15 个 ===")
print(prof.nlargest(15, "pct")[["col","n","pct","dl"]].to_string(index=False, float_format=lambda x: f"{x:.1f}"))

print("\n=== 覆盖最差的 10 个（样本数）===")
print(prof.nsmallest(10, "n")[["col","n","pct"]].to_string(index=False, float_format=lambda x: f"{x:.1f}"))

prof.to_csv(str(ROOT / "out" / "column_profile.csv"), index=False, encoding="utf-8-sig")
print("\n已写", OUT / "column_profile.csv")