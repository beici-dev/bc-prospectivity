# 一键复现全部结果。数据需先下载（00_download.py 会自动做）。
$ErrorActionPreference = "Continue"
$py = "python"
$steps = @(
  "src/00_download.py", "src/00b_convert.py", "src/01_profile.py", "src/02_labels.py", "src/03_features.py",
  "src/04_baseline.py", "src/05_ablation.py", "src/06_linear_check.py", "src/07_ratio_label.py",
  "src/08_transfer.py", "src/09_drop_test.py", "src/10_families.py",
  "src/11_map.py", "src/12_capture_curve.py", "src/13_geology.py",
  "src/14_sensitivity.py", "src/15_transfer_models.py"
)
foreach ($s in $steps) {
  Write-Host "=== $s ===" -ForegroundColor Cyan
  & $py -u $s
  if ($LASTEXITCODE -ne 0) { Write-Host "FAILED: $s" -ForegroundColor Red; exit 1 }
}
Write-Host "全部完成。结果在 out/ 和 figures/。" -ForegroundColor Green