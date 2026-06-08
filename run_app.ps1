# run_app.ps1 — launch the personalization-spike web app (CPU-only; no model load).
#   powershell -ExecutionPolicy Bypass -File .\run_app.ps1
# Then open http://localhost:8000
# Requires the MusicFM-FMA embeddings to already exist (run the A/B / full run first).
$ErrorActionPreference = "Stop"
& .\.venv\Scripts\Activate.ps1
Write-Host "Serving personalization spike on http://localhost:8000  (Ctrl+C to stop)" -ForegroundColor Green
uvicorn serve:app --port 8000
