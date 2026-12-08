# Reproduce the headline numbers in one command.
# Data must be downloaded first; 00_download.py does it automatically.
#
#   python -m venv .venv
#   .venv\Scripts\activate          (Windows)   |   source .venv/bin/activate  (macOS/Linux)
#   pip install -r requirements.txt
#   python src/99_reproduce.py
#
# 99_reproduce.py is the canonical entry point: it prints the labels table, the
# random-versus-spatial comparison and the true holdout. Everything else in src/
# is a single experiment behind a single number in the manuscript.

$ErrorActionPreference = "Continue"
$py = if (Test-Path ".venv/Scripts/python.exe") { ".venv/Scripts/python.exe" } else { "python" }

foreach ($s in @("src/99_reproduce.py")) {
    Write-Host "=== $s ===" -ForegroundColor Cyan
    & $py -u $s
    if ($LASTEXITCODE -ne 0) { Write-Host "FAILED: $s" -ForegroundColor Red; exit 1 }
}
Write-Host "Done. Results are in out/ and figures/." -ForegroundColor Green
