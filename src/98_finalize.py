# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 beici-dev
"""把作者姓名写进所有文件，然后重新生成 docx/pdf/投稿包。

用法：
    python src/98_finalize.py "Zhang San"
"""
import pathlib, sys, subprocess, shutil, re

NAME = sys.argv[1].strip() if len(sys.argv) > 1 else None
if not NAME:
    print('用法: python src/98_finalize.py "你的英文姓名"'); sys.exit(1)

ROOT = pathlib.Path(__file__).resolve().parent.parent
EMAIL = "z1215565586@gmail.com"

edits = [
    (ROOT/"scratch"/"mkdocx.py", '"Full name"', f'"{NAME}"'),
    (ROOT/"COVER-LETTER.md", "[Full name]", NAME),
    (ROOT/"CITATION.cff", 'name: "TODO: family name, given name"', f'name: "{NAME}"'),
]
for path, old, new in edits:
    if not path.exists():
        print(f"  跳过（不存在）: {path.name}"); continue
    t = path.read_text(encoding="utf-8")
    if old in t:
        t = t.replace(old, new)
        path.write_text(t, encoding="utf-8", newline="\n")
        print(f"  已写入 {path.name}")
    else:
        print(f"  未找到占位符: {path.name}")

# 重新生成 docx
py = sys.executable
print("\n生成 docx ...")
subprocess.run([py, str(ROOT/"scratch"/"mkdocx.py")], check=True)

# 重新生成投稿包
pkg = ROOT/"submission-package"
if pkg.exists(): shutil.rmtree(pkg)
(pkg/"figures").mkdir(parents=True)
for f in ["MANUSCRIPT.pdf","MANUSCRIPT.docx","COVER-LETTER.md","README.md","CITATION.cff"]:
    if (ROOT/f).exists(): shutil.copy2(ROOT/f, pkg/f)
for fig in (ROOT/"figures").glob("*.png"): shutil.copy2(fig, pkg/"figures"/fig.name)
print("投稿包已刷新:", pkg)

print(f"\n完成。作者名 = {NAME}  联系邮箱 = {EMAIL}")
print("下一步: 用 Word 打开 MANUSCRIPT.docx 导出 PDF，或运行转 PDF 命令。")
