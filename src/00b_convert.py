# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
import sys, time
import pathlib
ROOT = pathlib.Path(__file__).resolve().parent.parent
(ROOT / "out").mkdir(exist_ok=True)
(ROOT / "data").mkdir(exist_ok=True)
import pandas as pd

SRC = ROOT/"data"/"rgs"/"BCGS_GF2020-08"/"RGS2020_data.xlsx"
DST = ROOT/"data"/"litho.parquet"

if not SRC.exists():
    print(f"找不到 {SRC}\n请先运行 src/00_download.py", file=sys.stderr)
    sys.exit(1)

if DST.exists():
    print(f"[跳过] {DST.name} 已存在 ({DST.stat().st_size/1e6:.1f} MB)")
else:
    t0 = time.time()
    print("读取 litho 工作表（46 MB xlsx，约 1 分钟）...", flush=True)
    df = pd.read_excel(SRC, sheet_name="litho", engine="openpyxl")
    print(f"  {df.shape[0]} 行 x {df.shape[1]} 列，{time.time()-t0:.0f}s", flush=True)
    df.to_parquet(DST, index=False)
    print(f"已写 {DST}  ({DST.stat().st_size/1e6:.1f} MB)", flush=True)

print("下一步: python src/01_profile.py", flush=True)