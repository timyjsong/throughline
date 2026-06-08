"""
serve.py — interactive personalization for Throughline.

Tests whether *live feedback* (thumbs up/down + two knobs) closes the gap to
"good" and surfaces genuinely NEW in-pocket tracks — WITHOUT retraining any model.

It reuses the cached MusicFM-FMA embeddings + corpus that spike.py already built.
This server is CPU-only and pure numpy: it loads no model and imports no torch.
All session state lives CLIENT-SIDE (the page posts anchors/excluded/knobs each
call), so the server is stateless across requests.

Run:  uvicorn serve:app --port 8000   (see run_app.ps1)  ->  http://localhost:8000
"""

import json
import re

import numpy as np
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

# Reuse the spike's machinery — do NOT reimplement any of this.
from spike import SEEDS, CORPUS_JSON, load_embeddings, model_slug, _norm

MODEL = "musicfm-fma"
DUP_THRESH = 0.99        # skip candidates this close to an already-picked result (re-release dedup)
DERIVATIVE_THRESH = 0.97  # in explore mode, candidates this close to an anchor are "too derivative"

# ---------------------------------------------------------------------------
# Startup — load corpus + embeddings ONCE, resolve seed ids.
# ---------------------------------------------------------------------------
CORPUS = json.loads(CORPUS_JSON.read_text(encoding="utf-8"))
SLUG = model_slug(MODEL)                       # "musicfm_fma"
IDS, EMB = load_embeddings(CORPUS, SLUG)       # IDS: list[str], EMB: [N, D] L2-normalized
ROW = {tid: i for i, tid in enumerate(IDS)}    # track_id -> row in EMB


def _find_seed(artist, title):
    """Match a SEEDS (artist, title) to a corpus track that we actually have an
    embedding for: normalized artist contains-match AND normalized title contains-match."""
    na, nt = _norm(artist), _norm(title)
    for tid in IDS:                            # only ids with embeddings are searchable
        m = CORPUS[tid]
        ca, ct = _norm(m["artistName"]), _norm(m["trackName"])
        artist_ok = na and (na in ca or ca in na)
        title_ok = nt and (nt in ct or ct in nt)
        if artist_ok and title_ok:
            return tid
    return None


SEED_IDS = [t for t in (_find_seed(a, b) for a, b in SEEDS) if t]
SEED_SET = set(SEED_IDS)

print(f"[serve] corpus={len(CORPUS)} embedded={len(IDS)} dim="
      f"{EMB.shape[1] if len(IDS) else 0} seeds_resolved={len(SEED_IDS)}/{len(SEEDS)}")


# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------
class Anchor(BaseModel):
    id: str
    weight: float = 1.0


class RecommendReq(BaseModel):
    anchors: list[Anchor] = []
    excluded: list[str] = []
    breadth: float = 0.0    # knob 1: 0 = span all pockets, 1 = tight blended center
    explore: float = 0.0    # knob 2: 0 = exploit, 1 = explore
    top_k: int = 20


def _meta(tid):
    m = CORPUS[tid]
    return {"id": tid, "artist": m["artistName"], "title": m["trackName"],
            "previewUrl": m.get("previewUrl")}


_PAREN = re.compile(r"[\(\[].*?[\)\]]")   # strip "(...)" / "[...]" version tags


def _song_key(tid):
    """Same-song identity: normalized artist + base title with version tags stripped,
    so 'UFO' and 'UFO (Mixed)' / '(feat. …)' / '(Remaster)' collapse to one song."""
    m = CORPUS[tid]
    return (_norm(m["artistName"]), _norm(_PAREN.sub("", m["trackName"])))


# ---------------------------------------------------------------------------
# Scoring  —  two knobs + MMR.  (See the docstring at top for the contract.)
# ---------------------------------------------------------------------------
def recommend(req: RecommendReq):
    if len(IDS) == 0:
        return []

    # Keep only anchors we actually have embeddings for.
    anchors = [(a.id, float(a.weight)) for a in req.anchors if a.id in ROW]
    if not anchors:
        return []
    a_rows = np.array([ROW[aid] for aid, _ in anchors])
    a_w = np.array([w for _, w in anchors], dtype=np.float32)
    a_emb = EMB[a_rows]                                   # [K, D]
    K = len(anchors)

    # Candidate pool = everything except anchors, excluded, seeds — AND any track
    # that's the SAME SONG as an anchor/seed (a different release / "(Mixed)" / remaster
    # of a liked track isn't a discovery; track-id exclusion alone misses these).
    anchor_ids = SEED_SET | {aid for aid, _ in anchors}
    block = anchor_ids | set(req.excluded)
    anchor_songs = {_song_key(aid) for aid in anchor_ids}
    cand_rows = np.array([i for i, tid in enumerate(IDS)
                          if tid not in block and _song_key(tid) not in anchor_songs])
    if cand_rows.size == 0:
        return []
    cand_emb = EMB[cand_rows]                             # [M, D]

    # --- per-anchor weighted similarity:  s_i = w_i * cos(c, a_i)  (cos = dot, normalized)
    raw = cand_emb @ a_emb.T                              # [M, K] raw cosine to each anchor

    # Drop candidates near-identical to ANY anchor: a remaster/re-release of a liked
    # track isn't a "discovery", and surfacing it would fake the novelty signal this
    # spike exists to measure. Mirrors the >0.99 result dedup, applied to the anchors.
    keep = raw.max(axis=1) <= DUP_THRESH
    if not keep.all():
        cand_rows, cand_emb, raw = cand_rows[keep], cand_emb[keep], raw[keep]
        if cand_rows.size == 0:
            return []
    s = raw * a_w[None, :]                                # [M, K] weighted

    # --- KNOB 1: pocket-breadth -> soft top-k aggregation into relevance ---------
    # k = clamp(round(1 + breadth*(K-1)), 1, K).
    #   breadth=0 -> k=1   -> relevance = best single anchor  => list SPANS all pockets
    #                         (a track near ANY one liked pocket scores high).
    #   breadth=1 -> k=K   -> relevance = mean over all anchors => TIGHT blended center
    #                         (only tracks near the shared centroid score high).
    breadth = min(max(req.breadth, 0.0), 1.0)
    k = int(round(1 + breadth * (K - 1)))
    k = min(max(k, 1), K)
    # mean of the top-k of each row of s
    topk = np.sort(s, axis=1)[:, -k:]                     # [M, k] the k largest per candidate
    relevance = topk.mean(axis=1)                         # [M]

    # --- KNOB 2: explore/exploit -> MMR lambda + a gentle novelty penalty --------
    explore = min(max(req.explore, 0.0), 1.0)
    lam = 0.9 - 0.5 * explore                             # explore=0 -> 0.9 exploit; =1 -> 0.4 explore
    # In explore mode, gently discourage near-clones of the anchor set: if a
    # candidate's MAX raw cosine to ANY anchor exceeds 0.97, it's "too derivative".
    rel = relevance.copy()
    if explore > 0.5:
        max_to_anchor = raw.max(axis=1)                  # [M]
        derivative = max_to_anchor > DERIVATIVE_THRESH
        rel[derivative] -= 0.05                           # gentle, fixed nudge

    # --- Greedy MMR selection over the candidate pool ----------------------------
    # pick c maximizing  lam*rel(c) - (1-lam)*max_{s in selected} cos(c, s),
    # skipping near-duplicates (cos to an already-picked item > 0.99).
    top_k = max(int(req.top_k), 1)
    selected_rows = []           # rows into cand_emb of chosen results
    selected_idx = []            # the corresponding cand_emb rows for sim-to-selected
    remaining = np.ones(cand_emb.shape[0], dtype=bool)
    # max cosine from each candidate to the current selected set (starts at 0).
    max_to_sel = np.zeros(cand_emb.shape[0], dtype=np.float32)

    while len(selected_rows) < top_k and remaining.any():
        mmr = lam * rel - (1.0 - lam) * max_to_sel
        mmr[~remaining] = -np.inf
        pick = int(np.argmax(mmr))
        remaining[pick] = False
        # near-duplicate dedup against already-selected (mirror spike.neighbors()).
        if selected_idx and float(np.max(cand_emb[selected_idx] @ cand_emb[pick])) > DUP_THRESH:
            continue
        selected_rows.append(cand_rows[pick])
        selected_idx.append(pick)
        # update each remaining candidate's max cosine to the (now larger) selected set.
        sims_to_pick = cand_emb @ cand_emb[pick]
        max_to_sel = np.maximum(max_to_sel, sims_to_pick)

    # --- Build the response, incl. the nearest anchor (clone vs fresh-discovery signal).
    out = []
    for crow in selected_rows:
        cidx = np.where(cand_rows == crow)[0][0]          # row in cand_emb / raw / s
        # nearest anchor by RAW cosine (not weighted) — the most similar liked track.
        ai = int(np.argmax(raw[cidx]))
        anchor_tid = anchors[ai][0]
        am = CORPUS[anchor_tid]
        rec = _meta(IDS[crow])
        rec["relevance"] = round(float(relevance[cidx]), 4)
        rec["nearest_anchor"] = {"artist": am["artistName"], "title": am["trackName"],
                                 "sim": round(float(raw[cidx, ai]), 4)}
        out.append(rec)
    return out


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
app = FastAPI(title="Throughline personalization")


@app.post("/recommend")
def recommend_endpoint(req: RecommendReq):
    return {"results": recommend(req)}


@app.get("/seeds")
def seeds_endpoint():
    return {"seeds": [_meta(t) for t in SEED_IDS]}


@app.get("/", response_class=HTMLResponse)
def index():
    return PAGE


# ---------------------------------------------------------------------------
# Single-page UI (vanilla JS, inline; no build step). State lives in the page.
# ---------------------------------------------------------------------------
PAGE = """<!doctype html><html><head><meta charset="utf-8">
<title>Throughline — personalization</title>
<style>
 body{font-family:system-ui,Arial;max-width:900px;margin:24px auto;padding:0 16px;color:#222}
 h1{margin-bottom:2px} .how{color:#555;font-size:14px;margin:0 0 18px}
 .knobs{display:flex;gap:28px;flex-wrap:wrap;align-items:flex-end;background:#f6f8ff;
        padding:14px 16px;border-radius:8px;margin-bottom:14px}
 .knob{flex:1;min-width:260px} .knob label{font-weight:600;font-size:13px;display:block;margin-bottom:4px}
 .knob input[type=range]{width:100%} .ends{display:flex;justify-content:space-between;color:#888;font-size:11px}
 button{font:inherit;cursor:pointer;border:1px solid #bbb;background:#fff;border-radius:6px;padding:6px 14px}
 button.primary{background:#2b5fff;color:#fff;border-color:#2b5fff}
 .seeds,.tray{background:#f3f4f6;border-radius:8px;padding:10px 14px;margin:10px 0}
 .seeds b,.tray b{font-size:12px;letter-spacing:.04em;color:#666}
 .chip{display:inline-block;background:#fff;border:1px solid #ddd;border-radius:14px;
       padding:3px 10px;margin:4px 6px 0 0;font-size:13px}
 ol{padding-left:0;list-style:none} li{display:flex;align-items:center;gap:10px;padding:9px 4px;
       border-bottom:1px solid #eee;flex-wrap:wrap}
 .rank{width:26px;color:#999;text-align:right} .trk{flex:1;min-width:200px}
 .trk .sub{color:#999;font-size:12px} audio{height:30px}
 .up,.dn{border-radius:6px;padding:3px 9px} .up:hover{background:#e7f7ea} .dn:hover{background:#fde8e8}
 #status{color:#888;font-size:13px;margin-left:8px}
</style></head><body>
<h1>Throughline — interactive personalization</h1>
<p class="how">Listen, thumb tracks 👍/👎, then hit <b>Refine</b> — the list re-queries live from your feedback (no retraining). 👍 becomes an anchor; 👎 is excluded. Watch "near:" to tell fresh discoveries from clones of what you liked.</p>

<div class="knobs">
  <div class="knob">
    <label>pocket breadth</label>
    <input id="breadth" type="range" min="0" max="1" step="0.05" value="0">
    <div class="ends"><span>spans all your pockets</span><span>tight blended center</span></div>
  </div>
  <div class="knob">
    <label>explore / exploit</label>
    <input id="explore" type="range" min="0" max="1" step="0.05" value="0">
    <div class="ends"><span>exploit (safe)</span><span>explore (novel)</span></div>
  </div>
  <div>
    <button class="primary" onclick="refine()">Refine</button>
    <button onclick="reset()">Reset</button>
    <span id="status"></span>
  </div>
</div>

<div class="seeds"><b>SEEDS</b><div id="seedlist"></div></div>
<div class="tray"><b>YOUR ANCHORS (thumbed up)</b><div id="traylist"><span style="color:#999;font-size:13px">none yet</span></div></div>

<ol id="results"></ol>

<script>
// ----- client-side session state (server is stateless) -----
let SEEDS = [];          // [{id,artist,title,previewUrl}]
let anchors = [];        // [{id, weight, artist, title}] — starts as the seeds (weight 1.0)
let excluded = [];       // [id, ...] hard excludes (thumbs-down)
const seedIds = () => new Set(SEEDS.map(s => s.id));

async function loadSeeds() {
  const r = await fetch('/seeds');
  SEEDS = (await r.json()).seeds;
  document.getElementById('seedlist').innerHTML =
    SEEDS.map(s => `<span class="chip">${esc(s.artist)} — ${esc(s.title)}</span>`).join('') ||
    '<span style="color:#999;font-size:13px">no seeds resolved</span>';
}

function esc(s){const d=document.createElement('div');d.textContent=s==null?'':s;return d.innerHTML;}

function resetAnchorsToSeeds() {
  anchors = SEEDS.map(s => ({id:s.id, weight:1.0, artist:s.artist, title:s.title}));
  excluded = [];
  renderTray();
}

function renderTray() {
  const sids = seedIds();
  const extra = anchors.filter(a => !sids.has(a.id));
  document.getElementById('traylist').innerHTML = extra.length
    ? extra.map(a => `<span class="chip">${esc(a.artist)} — ${esc(a.title)} <small style="color:#aaa">w${a.weight.toFixed(2)}</small></span>`).join('')
    : '<span style="color:#999;font-size:13px">none yet</span>';
}

async function query() {
  document.getElementById('status').textContent = 'querying…';
  const body = {
    anchors: anchors.map(a => ({id:a.id, weight:a.weight})),
    excluded: excluded,
    breadth: parseFloat(document.getElementById('breadth').value),
    explore: parseFloat(document.getElementById('explore').value),
    top_k: 20
  };
  const r = await fetch('/recommend', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)});
  const data = await r.json();
  render(data.results || []);
  document.getElementById('status').textContent = (data.results||[]).length + ' results';
}

function render(results) {
  const ol = document.getElementById('results');
  ol.innerHTML = '';
  results.forEach((t, i) => {
    const li = document.createElement('li');
    const na = t.nearest_anchor || {};
    li.innerHTML =
      `<span class="rank">${i+1}</span>
       <span class="trk"><b>${esc(t.artist)}</b> — ${esc(t.title)}
         <span class="sub">rel ${t.relevance} · near: ${esc(na.artist)} — ${esc(na.title)} (${na.sim})</span></span>
       <audio controls preload="none" src="${t.previewUrl||''}"></audio>
       <button class="up">👍</button><button class="dn">👎</button>`;
    li.querySelector('.up').onclick = () => { thumbUp(t); li.remove(); };
    li.querySelector('.dn').onclick = () => { thumbDown(t); li.remove(); };
    ol.appendChild(li);
  });
}

function thumbUp(t) {
  if (!anchors.some(a => a.id === t.id))
    anchors.push({id:t.id, weight:1.0, artist:t.artist, title:t.title});
  renderTray();
}
function thumbDown(t) {
  if (!excluded.includes(t.id)) excluded.push(t.id);
}

function refine() {
  // recency decay: every NON-seed anchor *= 0.85 before this refine; seeds stay 1.0.
  const sids = seedIds();
  anchors.forEach(a => { if (!sids.has(a.id)) a.weight *= 0.85; });
  renderTray();
  query();
}

function reset() {
  document.getElementById('breadth').value = 0;
  document.getElementById('explore').value = 0;
  resetAnchorsToSeeds();
  query();
}

(async function init() {
  await loadSeeds();
  resetAnchorsToSeeds();
  query();   // initial list from just the seeds
})();
</script>
</body></html>"""
