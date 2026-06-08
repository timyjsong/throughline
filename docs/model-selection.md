# Choosing the embedding model

The discovery engine is only as good as its representation of a track. Everything
downstream — nearest-neighbor search, multi-seed centroids, the personalization
loop — runs on a single vector per song. So the first real decision was: **which
audio-embedding model best captures *sonic* similarity for discovery?**

"Sonic" is the operative word. The goal is not genre tagging or text-to-audio
matching; it is finding tracks that *feel* like a set of seeds — the same pocket,
the same texture — regardless of how popular they are or how they'd be labelled.

## The question, made testable

A good embedding for this task should do two things on a real, opinionated catalog:

- **In-pocket fit** — the nearest neighbors of a seed should genuinely sit in the
  same sonic neighborhood, not just share a coarse genre.
- **No off-genre leakage** — the results should *not* drift into unrelated
  territory (the classic failure: a tightly-curated alt corpus that suddenly
  surfaces mainstream pop or country because the model is keying on something
  generic rather than the feel).

## Candidates evaluated

| Model | Type | Notes |
|---|---|---|
| **LAION-CLAP** (`larger_clap_music`) | Generic audio-text contrastive | The permissive, widely-available baseline. 512-dim pooled embedding. |
| **MuQ** (`MuQ-large-msd-iter`) | Music-specialist SSL | Strong on published music benchmarks; ~1024-dim. |
| **MERT** (`MERT-v1-330M`) | Music-specialist SSL | Established music representation model; 1024-dim. |
| **MusicFM** (FMA checkpoint) | Music-specialist SSL | Conformer + random-projection quantizer; 1024-dim pooled; self-hostable. |

## Method

I built a real working corpus — roughly **16k tracks** assembled from free
30-second iTunes preview clips around a coherent musical neighborhood — and ran
the same seed sets through each model on the **identical corpus**. The pipeline
embeds every track, then ranks neighbors by cosine similarity for both single
seeds and a multi-seed centroid (the "what do these five songs share?" test).

The judgment was **by ear**: listen through each model's ranked list for the same
seeds and assess in-pocket fit and off-genre leakage directly. For a discovery
tool, perceived fit is the product metric — a leaderboard number for tag retrieval
does not tell you whether the results *feel* right.

## Finding

- **Music-specialist models clearly beat the generic audio-text model.** The
  CLAP baseline produced audible off-genre leakage — surfacing tracks well outside
  the seed neighborhood — which the specialist models did not. A generic
  permissive model was not an acceptable substitute for a music-specialist one.
- **MusicFM was chosen.** On the same corpus it matched the best specialist
  results by ear — sitting cleanly in the seed pocket with none of the generic
  model's drift — while being self-hostable and producing a usable **1024-dim
  pooled embedding** (mean-pooled over time from an intermediate layer). It is the
  model the rest of the project is built on.

## The engineering around the model

The model is the most expensive thing to change late — it is baked into every
cached embedding — so the code is built to make swapping and comparing models
cheap and safe:

- **Pluggable model backends.** Each backend is a small adapter exposing one
  contract: `embed(list_of_waveforms) -> [N, D] L2-normalized vectors`. CLAP, MuQ,
  MERT, and MusicFM each implement it; adding a model is adding one function.
  Selecting a model (or a comma-separated list, for an A/B) is a CLI argument.
- **Per-model embedding cache.** Vectors are cached on disk under
  `cache/emb/<model-slug>/<track-id>.npy`, written atomically (temp file then
  rename) so an interrupted run never leaves a partial vector. Re-running a model
  is instant; an A/B only embeds the model that hasn't been computed yet, over the
  exact same track set, which keeps the comparison valid.
- **Near-duplicate suppression in embedding space.** Metadata-based dedup can't
  catch re-releases, remasters, and "(Mixed)" variants that are sonically
  identical. So beyond title/artist dedup, candidates whose cosine similarity to an
  already-selected result exceeds a high threshold (0.99) are skipped — otherwise a
  "discovery" list would fill with clones of the same recording and fake its own
  novelty.
