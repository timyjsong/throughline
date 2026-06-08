# Model licensing & data provenance (due diligence)

This is a **non-commercial research and portfolio project**. The models below are
used under their respective licenses. This document exists because the licensing of
music representation models is unusually subtle, and investigating it up front — and
recording what I found — is part of doing the work responsibly.

The short version: in music representation learning, **a model being "open" rarely
means it is free for any use**. The constraint can live in the weights, in the
training data, or both — even when the source code is permissively licensed.

## The code-vs-weights trap

The recurring pattern across the field is that **the code license is not the weights
license**. A repository can ship its code under MIT or Apache while the actual model
weights carry a non-commercial restriction. Treating "the repo is MIT" as "the model
is free to use commercially" is the most common mistake here. Every license claim in
this project was checked at the source — the Hugging Face model-card `license:` field
or the repository `LICENSE` file — not from a blog or aggregator summary (one such
summary, for example, misreported a non-commercial model as permissive).

## What the candidates actually carry

| Model | Weights license | Training data | Notes |
|---|---|---|---|
| **MuQ** | CC-BY-NC (non-commercial) | Million Song Dataset (research) | Strong quality; weights are explicitly non-commercial. |
| **MERT** | CC-BY-NC (non-commercial) | Large in-house corpus | Music-specialist; weights non-commercial. |
| **LAION-CLAP** | Apache-2.0 (permissive) | LAION audio datasets | Generic audio-text; the data lineage is a known soft spot. |
| **MusicFM (FMA ckpt)** | MIT-tagged | Free Music Archive (`fma_large`) | Permissive *weights tag*; see the two caveats below. |

## The two layers of a provenance question

A model can be clean on its **weights license** and still raise a question on its
**training-data provenance**. These are independent, and both matter:

1. **Weights license** — is the released artifact itself granted under permissive
   terms?
2. **Training-data provenance** — what was the model trained on, and do any
   restrictions on that data extend to a model trained on it?

### MusicFM, specifically

MusicFM is the model this project runs on, so I looked at it most closely:

- **Weights.** The Hugging Face card tags the weights `mit`, but the card has no
  prose — the tag is inherited by default rather than spelled out as a deliberate
  checkpoint-scoped grant. The repository `LICENSE` (MIT, with one file Apache-2.0)
  is, read literally, code-scoped; the checkpoints live on Hugging Face, not in the
  repo. So the weights grant is real but thin.
- **Training data.** The public checkpoint was trained on the Free Music Archive's
  `fma_large` set. FMA is often described as "Creative Commons audio," but it is
  *mixed-license*: it includes CC-BY and CC0 (commercially usable) **alongside**
  CC-BY-NC and CC-BY-ND (non-commercial / no-derivatives) tracks. FMA's only filter
  at creation removed tracks that couldn't be redistributed at all — it did not
  filter out the non-commercial ones. So the corpus is substantially non-commercial.

Whether a non-commercial restriction on *training data* extends to *downstream use*
of a model trained on it is **legally unsettled** — there is no binding answer in any
major jurisdiction on whether model weights are a "derivative work" of their training
audio. Creative Commons' own guidance leans toward the restriction potentially
extending downstream; a fair-use reading leans the other way. It is an open question,
not a resolved fact.

## A field-wide reality

This isn't a quirk of one model. Across the field, **no widely-available,
self-hostable music model is unambiguously clean on *both* its weights and its
training data** — music corpora are almost entirely copyrighted or non-commercial.
The strongest-quality open models (MuQ, MERT, and newer entrants like OMAR-RQ) ship
non-commercial weights; the permissively-licensed ones are generic audio models; and
even generation models marketed as "trained on licensed data" frequently don't name
their datasets. I evaluated several candidates against both axes and reached the same
wall each time.

## Takeaway

For a non-commercial research and portfolio project, these models are used under
their respective licenses and that is a sound footing. The value of this document is
not a clearance — it's that the constraints were **investigated and made explicit**:
the code-vs-weights distinction, the data-provenance question, and the
legally-unsettled downstream-use issue are all known and recorded, rather than
discovered later. Anyone considering a commercial direction would treat the embedding
model as a deliberate, named decision — re-confirming the weights grant in writing,
taking a model under a paid/dual-license offer (some labs publish one on request), or
training on a verifiably clean corpus — rather than assuming "open" means "free to
ship."

*This is documentation of due diligence, not legal advice.*
