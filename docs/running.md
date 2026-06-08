# Running Throughline

Two things to run: the **discovery pipeline** (builds a corpus, embeds it, writes an
HTML page of results you listen through) and the **personalization app** (a small
local web app where you thumb tracks up/down and re-rank live).

## Requirements

This runs on **Windows with an NVIDIA GPU**. The setup script installs PyTorch built
for **CUDA 12.8 (cu128)**, which is required for recent (Blackwell-class) cards —
the default PyTorch wheels don't ship kernels for them. The embedding step needs the
GPU; the personalization app is CPU-only (it loads cached vectors and does plain
NumPy math, no model load).

## 1. Setup (once)

```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1
```

This installs [`uv`](https://astral.sh/uv), creates an isolated **Python 3.12**
virtual environment (`.venv`), installs cu128 PyTorch plus the model backends, and
clones the MusicFM repo next to the code (it isn't on PyPI). At the end it prints
whether the GPU is visible to PyTorch — you want `CUDA available: True`.

## 2. Build the corpus + embeddings

Smoke-test first — five seeds and a tiny corpus, ~1 minute, proves the whole
pipeline works end to end:

```powershell
powershell -ExecutionPolicy Bypass -File .\run.ps1 -Smoke
```

Then the full run. It downloads 30-second preview clips, embeds every track on the
GPU, and caches everything under `cache/`, so re-runs are cheap:

```powershell
powershell -ExecutionPolicy Bypass -File .\run.ps1
```

Open the generated **`results_<model>.html`** in a browser. Each row has an inline
player. The **★ Centroid** list at the bottom — the multi-seed "what do these songs
share?" test — is the one to listen to first.

### Swapping models / running an A/B

The pipeline is model-agnostic. Pass `-Model` with a Hugging Face id (or a
comma-separated list to compare several on the **same corpus**):

```powershell
# single model
powershell -ExecutionPolicy Bypass -File .\run.ps1 -Model "musicfm-fma"

# A/B two models on the identical track set
powershell -ExecutionPolicy Bypass -File .\run.ps1 -Model "OpenMuQ/MuQ-large-msd-iter,musicfm-fma"
```

Each model gets its own embedding cache (`cache/emb/<model-slug>/`), so an A/B only
embeds whichever model hasn't been computed yet — the already-cached one is reused,
which keeps the comparison valid. Compare the per-model `results_*.html` files side by
side (same seeds, same positions). **Don't delete `cache/corpus.json` between models**
in an A/B — both must embed the identical track set.

Useful flags:

- `-MaxTracks 5000` — larger corpus = denser neighbors, longer first run.
- `corpus_artists.txt` — one artist per line to override the built-in neighborhood.

## 3. Launch the personalization app

```powershell
powershell -ExecutionPolicy Bypass -File .\run_app.ps1
```

Then open **http://localhost:8000**.

It needs the MusicFM-FMA embeddings to already exist, so run the full pipeline (or an
A/B that includes `musicfm-fma`) first — it reads `cache/corpus.json` and
`cache/emb/musicfm_fma/`. Thumb tracks up/down, adjust the two knobs, and hit
**Refine**; the list re-ranks on the spot. **No model is retrained** — thumbs build
an anchor set and the ranking is recomputed from the cached vectors. Each result shows
its nearest anchor so you can tell a fresh discovery from a clone of something you
already liked.

### The two knobs

- **Pocket breadth** — spans all your pockets ↔ tight blended center. At one extreme
  the list is the best match to any single thing you liked (broad); at the other it's
  the shared center of everything you liked (tight).
- **Explore / exploit** — safe ↔ novel. Higher explore pushes the ranking toward
  genuinely new in-pocket tracks and away from near-clones of your anchors (via MMR
  diversity plus a gentle penalty on candidates too similar to what you've already
  picked).

Reset returns to the original five seeds.

## Troubleshooting

- **`CUDA available: False`** — the cu128 PyTorch install didn't take. Re-run
  `setup.ps1` and make sure the NVIDIA driver is current. Without CUDA the embedding
  step falls back to slow CPU.
- **`uv` not found after setup** — close and reopen PowerShell (PATH refresh), then
  re-run.
- **A few tracks fail to download or decode** — expected; the pipeline skips them and
  continues.
- **First MusicFM run pauses to download** — it lazily pulls its checkpoint (~1.3 GB)
  from Hugging Face on first use, then caches it.
