# run.ps1 — run the spike.
#   Smoke test (do this first):  powershell -ExecutionPolicy Bypass -File .\run.ps1 -Smoke
#   Full run:                    powershell -ExecutionPolicy Bypass -File .\run.ps1
param(
    [switch]$Smoke,
    [int]$MaxTracks = 20000,
    [string]$Model = "laion/larger_clap_music"
)
$ErrorActionPreference = "Stop"
& .\.venv\Scripts\Activate.ps1
if ($Smoke) {
    python spike.py --smoke --model $Model
} else {
    python spike.py --max-tracks $MaxTracks --model $Model
}
Write-Host "`nDone. Open the results_*.html file in your browser." -ForegroundColor Green
