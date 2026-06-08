# Product validation & the decision not to commercialize

The technical core of this project works: self-supervised audio embeddings find a
listener's pocket, multi-seed centroids surface a shared throughline, and a live
feedback loop re-ranks on the fly. The harder question was never the tech — it was
**whether there is a defensible *commercial* product here.** I researched that
question deliberately before committing to a commercial build, and the honest answer
shaped the scope of the project.

## The question

The proposed wedge was "discovery you control": **multi-seed blending** (find the
shared sonic core of several specific songs), **popularity-blind pure-sonic
similarity** (surface long-tail tracks a popularity-biased engine won't), and
**steerable, transparent discovery** (dials plus "why this track"). Is that a real,
defensible product, or a feature?

## What I analyzed

**Demand signals.** There is genuine, recurring pain around algorithmic discovery:

- A **multi-seed discovery feature existed and was removed** by the dominant
  incumbent (playlist-seeded radio), and its removal drew sustained, multi-year user
  demand to bring it back. That is a real signal that the multi-seed primitive has
  value.
- **"Algorithm fatigue"** is documented and increasingly covered in mainstream
  press — complaints that recommendations cycle through familiar sounds and that
  discovery has become passive and opaque.
- Surveys show broad *interest* in finding new music, especially among younger
  listeners.

But the same research showed the demand is **shallow where it needs to be deep**: a
large majority of listeners report being *satisfied* with how they discover music
today, and discovery is dominated by passive social/UGC feeds rather than deliberate
"sit down and blend seeds" sessions. The dissatisfied cohort overlaps heavily with
effort-tolerant enthusiasts — a niche, not a mainstream market.

**Competitive landscape.** The historical record for indie consumer discovery tools
is sobering:

- The closest analogue — a tool built on its own audio embeddings and
  nearest-neighbor search ("songs that sound like this") — went viral but
  **remained a small, unfunded project years later.** Same architecture, same
  thesis, executed first; virality did not convert to retention or revenue.
- Beloved power-user discovery tools have been **killed by platform dependency**
  (loss of data access shut them down outright), and standalone discovery services
  have historically been **absorbed into players** rather than sustained on their
  own.
- The recurring lesson is structural: **discovery tends to be a feature, not a
  product.** It is a moment, not a daily habit; the handoff from "discover here" to
  "play there" is friction the incumbent never pays; and the strongest retention
  lever (collaborative filtering) needs a crowd a solo project doesn't have.

**The incumbent is occupying the wedge.** During this research, the dominant
streaming platform shipped features squarely into the same space — natural-language
playlist steering with per-track "why it was selected," and controls to shape your
own recommendations — covering much of the pitch natively, for free, with playback
built in. The genuinely uncontested residue (example-first multi-seed blending,
popularity-blind results) is real but narrow, and aimed at the long-tail niche rather
than the mainstream.

## The finding

**Demand is real but niche; the space is historically hard for indie consumer
discovery tools; and the incumbent is moving into the wedge.** The pain is genuine
and the multi-seed angle is a real (if narrow) seam — but the evidence does not
support a mass-market commercial bet, and the failure pattern for this category is
strikingly consistent across primary sources.

## The decision

I deliberately scoped this as a **research and portfolio project, not a commercial
build.**

Framed that way, the analysis flips from cautionary to clean. As a personal tool and
an engineering showcase, none of the commercial killers apply — there's no customer
acquisition problem, no incumbent to out-execute, no monetization to prove, and the
non-commercial licensing question (see [licensing.md](licensing.md)) largely stops
mattering. What remains is exactly what the project set out to demonstrate: a working
discovery engine built on self-supervised audio embeddings, an interactive
personalization loop, and the engineering judgment to evaluate models, licenses, and
markets honestly.

**Knowing when not to build is part of engineering.** The market work didn't kill the
project — it pointed it at the framing where it succeeds, and documented why.
