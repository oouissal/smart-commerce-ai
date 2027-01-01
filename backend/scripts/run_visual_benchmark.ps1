# Runs the CIFAR-10 visual-search benchmark with status markers so
# GET /api/benchmark/visual-search can report running / failed states.
#
# Markers live next to the report files (artifacts/reports/):
#   .visual-search-bench.running  - present while the benchmark runs
#   .visual-search-bench.failed   - written when the benchmark exits non-zero
#
# The benchmark script itself is NOT modified: it still writes the same
# dated JSON report and returns the same exit code.
#
# Usage (from backend/):
#   powershell -ExecutionPolicy Bypass -File scripts\run_visual_benchmark.ps1 `
#       --gallery-size 10000 --query-size 2000 --scale-n 50000

param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$BenchmarkArgs = @()
)

$ErrorActionPreference = "Stop"

$reportsDir = Join-Path $PSScriptRoot "..\..\artifacts\reports"
New-Item -ItemType Directory -Force -Path $reportsDir | Out-Null

$runningMarker = Join-Path $reportsDir ".visual-search-bench.running"
$failedMarker = Join-Path $reportsDir ".visual-search-bench.failed"

# Clear stale markers from any previous run before starting.
Remove-Item $runningMarker, $failedMarker -Force -ErrorAction SilentlyContinue

$venvPython = Join-Path $PSScriptRoot "..\.venv\Scripts\python.exe"
$python = if (Test-Path $venvPython) { $venvPython } else { "python" }
$script = Join-Path $PSScriptRoot "benchmark_visual_search.py"

Set-Content -Path $runningMarker -Value "started $(Get-Date -Format o) pid $PID"

& $python $script @BenchmarkArgs
$exitCode = $LASTEXITCODE

Remove-Item $runningMarker -Force -ErrorAction SilentlyContinue
if ($exitCode -ne 0) {
    Set-Content -Path $failedMarker -Value `
        "benchmark exited with code $exitCode at $(Get-Date -Format o)"
}

exit $exitCode
