# setup.ps1 — one-shot environment setup for Throughline.
# Run once:  powershell -ExecutionPolicy Bypass -File .\setup.ps1
$ErrorActionPreference = "Stop"
Write-Host "=== Throughline setup ===" -ForegroundColor Cyan

# 1. Ensure uv is installed (fast Python/venv/package manager).
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host "Installing uv..." -ForegroundColor Yellow
    irm https://astral.sh/uv/install.ps1 | iex
    $env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
}
uv --version

# 2. Create a Python 3.12 venv. uv fetches 3.12 in isolation — your system 3.14 is untouched.
Write-Host "Creating Python 3.12 venv (.venv)..." -ForegroundColor Yellow
uv venv --python 3.12 .venv
& .\.venv\Scripts\Activate.ps1

# 3. PyTorch with CUDA 12.8 — REQUIRED for your RTX 5060 (Blackwell / sm_120).
#    The default wheels do NOT have kernels for this card; cu128 does.
Write-Host "Installing PyTorch (cu128 for RTX 5060)..." -ForegroundColor Yellow
uv pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128

# 4. Everything else (model loaders, audio decode, http).
Write-Host "Installing remaining deps..." -ForegroundColor Yellow
uv pip install transformers av numpy requests tqdm fastapi uvicorn

# 4b. Specialist music models for the A/B: MuQ (primary), nnAudio (MERT/MusicFM mel), einops (MusicFM).
Write-Host "Installing music-model backends (muq, nnAudio, einops)..." -ForegroundColor Yellow
uv pip install muq nnAudio einops

# 4c. Re-assert cu128 torch in case a dep above pulled a different build (protects your RTX 5060).
Write-Host "Re-asserting cu128 PyTorch..." -ForegroundColor Yellow
uv pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128

# 4d. MusicFM is NOT on PyPI — clone it next to spike.py so `import musicfm` resolves.
#     (The commercially-licensable music-specialist candidate for the A/B.)
if (-not (Test-Path .\musicfm)) {
    Write-Host "Cloning MusicFM..." -ForegroundColor Yellow
    git clone https://github.com/minzwon/musicfm.git
} else {
    Write-Host "MusicFM repo already present." -ForegroundColor Green
}

# 5. Verify the GPU is actually visible to torch.
Write-Host "`nVerifying GPU..." -ForegroundColor Cyan
python -c "import torch; print('torch', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')"

Write-Host "`nIf you see 'CUDA available: True' and your GPU name, you're set." -ForegroundColor Green
Write-Host "Next:  powershell -ExecutionPolicy Bypass -File .\run.ps1 -Smoke" -ForegroundColor Green
