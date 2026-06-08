"""
Throughline — does audio-embedding similarity capture the feel of a set of seed tracks?

Pipeline:
  1. Resolve the 5 seed tracks on iTunes (free 30s previews).
  2. Build a Korean-alt corpus by searching iTunes for a list of artists.
  3. Download previews, decode to waveform, embed with a music-tuned CLAP model.
  4. For each seed: single-seed nearest neighbors. For all 5: the *centroid* neighbors.
  5. Write results.html — ranked lists with inline 30s players, to listen and judge.

Run `python spike.py --smoke` first (5 seeds + a tiny corpus) to validate setup fast.
Then `python spike.py` for the full run. Everything caches under ./cache so re-runs are cheap.
"""

import argparse
import html
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# Keep the HuggingFace model cache INSIDE the project (./cache/hf) so deleting
# this folder takes the downloaded model with it — no stray ~/.cache/huggingface.
os.environ.setdefault("HF_HOME", str(Path("cache/hf").resolve()))

import numpy as np
import requests
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
SR = 48000                 # CLAP native sample rate
WINDOW_SEC = 10            # embed a fixed 10s window (CLAP's effective span)
OFFSET_SEC = 5            # skip the first 5s (intros) when there's room
DEFAULT_MODEL = "laion/larger_clap_music"   # music-tuned CLAP, transformers-native
TOP_K = 15

CACHE = Path("cache")
AUDIO_DIR = CACHE / "audio"
EMB_DIR = CACHE / "emb"
CORPUS_JSON = CACHE / "corpus.json"

# The 5 seeds (artist, title) — resolved to iTunes previews at runtime.
SEEDS = [
    ("Gemini", "UFO"),
    ("SE SO NEON", "NAN CHUN"),
    ("Tabber", "Chi-Ka"),
    ("DPR IAN", "Calico"),
    ("Primary", "Rubber"),
]

# Korean alt / indie / R&B / hip-hop artists — defines the corpus neighborhood.
# Edit cache/../corpus_artists.txt (one per line) to override this list.
DEFAULT_ARTISTS = [
    # R&B / soul / alt-R&B
    "DPR IAN", "DPR LIVE", "DEAN", "Crush", "Zion.T", "Colde", "offonoff", "Dvwn",
    "Sam Kim", "eaJ", "DAVII", "Jinbo", "Sumin", "Hoody", "Junny", "Jeebanoff",
    "George", "Thama", "sogumm", "Jclef", "GIST", "Qim Isle", "So Soo Bin", "O3ohn",
    "Rad Museum", "Baek Yerin", "Heize", "Sole", "Lee Hi", "SURAN", "JAMIE", "Bryn",
    # producers
    "Primary", "Code Kunst", "GroovyRoom", "Slom", "Frants", "Cosmic Boy", "Gray",
    # hip-hop
    "Epik High", "Tablo", "Beenzino", "ZICO", "Loco", "pH-1", "Sik-K", "Owen",
    "ASH ISLAND", "Punchnello", "BIG Naughty", "Woodie Gochild", "Wonstein",
    "Khundi Panda", "Sokodomo", "Mommy Son", "Jay Park", "Dynamic Duo", "Gaeko",
    "Simon Dominic", "The Quiett", "Dok2", "Hash Swan", "Nucksal", "Changmo",
    "Kid Milli", "YUNHWAY", "Don Mills", "Reddy", "Huckleberry P", "Paloalto",
    "Jvcki Wai", "Don Malik", "Loopy", "nafla", "Hangzoo", "BewhY", "Justhis",
    "Kim Ximya", "Geegooin", "Crucial Star", "Coogie", "Blase", "Rohann", "Yuzion",
    "Swervy", "Tabber", "Gemini", "Seori",
    # indie / alt-rock / bands
    "Hyukoh", "Oh Hyuk", "SE SO NEON", "So!YoON!", "Jannabi", "ADOY",
    "The Black Skirts", "Silica Gel", "The Volunteers", "Glen Check", "Lucid Fall",
    "wave to earth", "Nell", "The Rose", "DAY6", "Touched", "Wetter", "Thornapple",
    "Jaurim", "Guckkasten", "Say Sue Me", "Parannoul", "Mid-Air Thief",
    "The Solutions", "Hippy Was Gipsy", "Soran", "Standing Egg", "10cm", "CHEEZE",
    # indie-pop / city-pop / dream
    "Yukika", "Lim Kim", "CIFIKA", "Sondia", "Sunwoojunga", "Oohyo", "LUCIA",
    "Yozoh", "Car, the garden",
    # --- NON-KOREAN feel-test (is the match really about feel, not language?) ---
    # pan-Asian + Western alt-R&B / bedroom / indie that may share the seeds' feel:
    "NIKI", "Rich Brian", "Joji", "keshi", "Phum Viphurit", "Yot Club", "Cuco",
    "boy pablo", "No Vacation", "Clairo", "Men I Trust", "Rex Orange County",
    "Steve Lacy", "Daniel Caesar", "Brent Faiyaz", "Giveon", "6LACK", "Frank Ocean",
    "Snoh Aalegra", "Omar Apollo", "Dijon", "Mk.gee", "Faye Webster", "Still Woozy",
    "Mac DeMarco", "Yellow Days", "Gus Dapperton", "HOMESHAKE", "Toro y Moi",
    "Jeremy Zucker", "mxmtoon", "Wallows", "beabadoobee", "Crumb",
    # deliberate DISTRACTORS — should NOT rank near the seeds if feel-matching works:
    "Morgan Wallen", "Martin Garrix", "Metallica", "Imagine Dragons", "100 gecs",
]


# ---------------------------------------------------------------------------
# iTunes
# ---------------------------------------------------------------------------
def itunes_search(term, limit=200):
    url = "https://itunes.apple.com/search"
    params = {"term": term, "entity": "song", "limit": limit, "country": "US"}
    for attempt in range(3):
        try:
            r = requests.get(url, params=params, timeout=20)
            r.raise_for_status()
            return r.json().get("results", [])
        except Exception as e:
            if attempt == 2:
                print(f"  ! iTunes search failed for {term!r}: {e}")
                return []
            time.sleep(1.5)


def _norm(s):
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


def resolve_seed(artist, title):
    """Find the best iTunes match for a seed track."""
    results = itunes_search(f"{artist} {title}", limit=25)
    nt = _norm(title)
    best = None
    for r in results:
        if not r.get("previewUrl"):
            continue
        rn = _norm(r.get("trackName"))
        if nt and (nt in rn or rn in nt):
            best = r
            break
        if best is None:
            best = r  # fallback: first with a preview
    return best


def track_record(r):
    return {
        "trackId": str(r["trackId"]),
        "trackName": r.get("trackName", "?"),
        "artistName": r.get("artistName", "?"),
        "previewUrl": r.get("previewUrl"),
        "genre": r.get("primaryGenreName", ""),
    }


# --- Cleaning: drop non-songs, collapse duplicate releases ---------------------
# High-confidence "not a real song" markers (instrumental / karaoke / MR / live /
# commentary), in EN + KR. Conservative on purpose — bracketed/version forms only
# for ambiguous tokens (mr/live/inst) to avoid nuking real titles.
_JUNK_BRACKET = re.compile(r"[\(\[]\s*(inst\.?|instrumental|mr|karaoke|live|반주|노래방|라이브)\b", re.I)
_JUNK_WORD = re.compile(r"\b(instrumental|karaoke|commentary|narration)\b", re.I)
_JUNK_VER = re.compile(r"\b(inst|mr|live)\.?\s*(ver|version)\b", re.I)
_JUNK_MISC = re.compile(r"\binst\.|반주|노래방|인스트루?멘탈", re.I)
_FEAT_RE = re.compile(r"\(?\s*(feat|ft|with)\.?\s[^)]*\)?", re.I)

# Genres that are never a "real song" in our sense (orchestral score, classical, spoken).
# Catches things the TITLE filter misses — e.g. "Separatist Droid Army March" (a soundtrack).
_JUNK_GENRES = {"soundtrack", "classical", "classical crossover", "holiday", "spoken word",
                "books", "audiobooks", "comedy", "instrumental", "new age", "karaoke"}


def is_junk_genre(genre):
    return (genre or "").strip().lower() in _JUNK_GENRES


def is_junk(title):
    t = title or ""
    return bool(_JUNK_BRACKET.search(t) or _JUNK_WORD.search(t)
                or _JUNK_VER.search(t) or _JUNK_MISC.search(t))


def dedup_key(artist, title):
    # strip feat credits so "UFO" and "UFO (feat. Seori)" collapse; keep remix/etc.
    return (_norm(artist), _norm(_FEAT_RE.sub("", title or "")))


def clean_corpus(corpus, seed_ids):
    """Drop non-songs and duplicate releases. Seeds are always kept."""
    seeds = {t for t in seed_ids if t}
    order = [t for t in seeds if t in corpus] + [t for t in corpus if t not in seeds]
    kept, seen, n_junk, n_dup = {}, {}, 0, 0
    for tid in order:
        meta = corpus[tid]
        is_seed = tid in seeds
        if not is_seed and is_junk(meta["trackName"]):
            n_junk += 1
            continue
        key = dedup_key(meta["artistName"], meta["trackName"])
        if not is_seed and key in seen:
            n_dup += 1
            continue
        seen[key] = tid
        kept[tid] = meta
    print(f"Cleaned corpus: {len(kept)} kept  (dropped {n_junk} non-songs, {n_dup} duplicates)")
    return kept


def build_corpus(artists, max_tracks, seed_ids_meta):
    """Return {trackId: record}. Seeds are guaranteed present."""
    corpus = {}
    for tid, meta in seed_ids_meta.items():
        corpus[tid] = meta
    for artist in tqdm(artists, desc="corpus (iTunes)"):
        for r in itunes_search(artist, limit=200):
            if (not r.get("previewUrl") or is_junk(r.get("trackName"))
                    or is_junk_genre(r.get("primaryGenreName"))):
                continue
            tid = str(r["trackId"])
            if tid not in corpus:
                corpus[tid] = track_record(r)
    # cap, but always keep the seeds
    if len(corpus) > max_tracks:
        keep = dict(seed_ids_meta)
        for tid, meta in corpus.items():
            if len(keep) >= max_tracks:
                break
            keep[tid] = meta
        corpus = keep
    return corpus


# ---------------------------------------------------------------------------
# Audio download + decode
# ---------------------------------------------------------------------------
def _download_one(item):
    tid, meta = item
    dst = AUDIO_DIR / f"{tid}.m4a"
    if dst.exists() and dst.stat().st_size > 0:
        return
    try:
        resp = requests.get(meta["previewUrl"], timeout=30)
        resp.raise_for_status()
        dst.write_bytes(resp.content)
    except Exception:
        pass  # skip failures; embed step ignores missing files


def download_previews(corpus):
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    items = list(corpus.items())
    with ThreadPoolExecutor(max_workers=16) as ex:  # 16x faster than serial
        list(tqdm(ex.map(_download_one, items), total=len(items), desc="download"))


def decode_audio(path, target_sr=SR):
    """Decode m4a/AAC -> mono float32 numpy at target_sr using PyAV (bundled ffmpeg)."""
    import av
    try:
        container = av.open(str(path))
        resampler = av.audio.resampler.AudioResampler(format="flt", layout="mono", rate=target_sr)
        chunks = []

        def _frames(out):
            if out is None:
                return []
            return out if isinstance(out, list) else [out]

        for frame in container.decode(audio=0):
            for rs in _frames(resampler.resample(frame)):
                chunks.append(rs.to_ndarray().reshape(-1))
        for rs in _frames(resampler.resample(None)):  # flush
            chunks.append(rs.to_ndarray().reshape(-1))
        container.close()
        if not chunks:
            return None
        return np.concatenate(chunks).astype(np.float32)
    except Exception as e:
        print(f"  ! decode failed {path.name}: {e}")
        return None


def fix_length(wave, sr):
    n = int(WINDOW_SEC * sr)
    start = int(OFFSET_SEC * sr)
    seg = wave[start:start + n]
    if len(seg) < n:
        seg = wave[:n]
    if len(seg) < n:
        seg = np.pad(seg, (0, n - len(seg)))
    return seg.astype(np.float32)


# ---------------------------------------------------------------------------
# Embedding — pluggable backend (CLAP / MuQ / MERT), per-model cache
# ---------------------------------------------------------------------------
def model_slug(model_name):
    return re.sub(r"[^A-Za-z0-9]+", "_", model_name).strip("_")


def build_backend(model_name):
    """Return (device, sample_rate, embed_fn). embed_fn(list_of_waves) -> [N, D] L2-normalized np.float32."""
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nDevice: {device}")
    if device == "cpu":
        print("  !! WARNING: CUDA not available — the cu128 torch install did not take. Will be slow.")
    else:
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
    name = model_name.lower()

    def to_np(feats):
        return torch.nn.functional.normalize(feats, dim=-1).cpu().numpy().astype(np.float32)

    if "clap" in name:
        from transformers import ClapModel, ClapProcessor
        print(f"Loading CLAP: {model_name}")
        model = ClapModel.from_pretrained(model_name).to(device).eval()
        processor = ClapProcessor.from_pretrained(model_name)

        @torch.no_grad()
        def embed(waves):
            inputs = processor(audio=waves, sampling_rate=48000, return_tensors="pt")
            inputs = {k: v.to(device) for k, v in inputs.items()}
            out = model.get_audio_features(**inputs)
            if isinstance(out, torch.Tensor):
                feats = out
            else:  # transformers 5.x returns a model-output object
                feats = getattr(out, "pooler_output", None)
                if feats is None:
                    feats = out.last_hidden_state.mean(dim=1)
            return to_np(feats)

        return device, 48000, embed

    if "muq" in name:
        from muq import MuQ
        print(f"Loading MuQ: {model_name}")
        model = MuQ.from_pretrained(model_name).to(device).eval()

        @torch.no_grad()
        def embed(waves):
            x = torch.from_numpy(np.stack(waves)).to(device)  # [B, T] float32 @ 24k
            out = model(x, output_hidden_states=True)
            return to_np(out.last_hidden_state.mean(dim=1))

        return device, 24000, embed

    if "musicfm" in name:
        # MusicFM (ByteDance) — the one commercially-licensable music-specialist
        # candidate. NOT a pip package: cloned next to this file (see setup.ps1),
        # imported as the `musicfm` package; checkpoints pulled lazily from HF.
        # The name picks the checkpoint: "musicfm-msd" -> stronger MSD ckpt (carries
        # MSD provenance risk); anything else -> "musicfm-fma" = the commercially-CLEAN
        # FMA ckpt (Creative-Commons training data). Default the A/B to FMA.
        from huggingface_hub import hf_hub_download
        sys.path.insert(0, str(Path(__file__).resolve().parent))  # so `import musicfm` (the clone) resolves
        from musicfm.model.musicfm_25hz import MusicFM25Hz
        which = "msd" if "msd" in name else "fma"
        print(f"Loading MusicFM ({which} checkpoint)")
        ckpt = hf_hub_download("minzwon/MusicFM", f"pretrained_{which}.pt")
        stats = hf_hub_download("minzwon/MusicFM", f"{which}_stats.json")
        model = MusicFM25Hz(is_flash=False, stat_path=stats, model_path=ckpt).to(device).eval()

        @torch.no_grad()
        def embed(waves):
            x = torch.from_numpy(np.stack(waves)).to(device)   # [B, T] float32 @ 24k
            emb = model.get_latent(x, layer_ix=7)              # [B, time, 1024]; normalization is internal
            return to_np(emb.mean(dim=1))                      # mean-pool over time -> [B, 1024]

        return device, 24000, embed

    if "mert" in name:
        from transformers import AutoModel, Wav2Vec2FeatureExtractor
        print(f"Loading MERT: {model_name}")
        model = AutoModel.from_pretrained(model_name, trust_remote_code=True).to(device).eval()
        processor = Wav2Vec2FeatureExtractor.from_pretrained(model_name, trust_remote_code=True)

        @torch.no_grad()
        def embed(waves):
            inputs = processor(waves, sampling_rate=24000, return_tensors="pt")
            inputs = {k: v.to(device) for k, v in inputs.items()}
            out = model(**inputs, output_hidden_states=True)
            return to_np(out.last_hidden_state.mean(dim=1))

        return device, 24000, embed

    raise SystemExit(f"Unknown model '{model_name}' — its name must contain clap, muq, or mert.")


def embed_corpus(corpus, model_name, batch_size=16, decode_workers=10):
    """Embed every track; cache per-model at cache/emb/<slug>/<tid>.npy. Returns slug."""
    slug = model_slug(model_name)
    out_dir = EMB_DIR / slug
    out_dir.mkdir(parents=True, exist_ok=True)
    # one-time: fold the old flat CLAP cache into its model dir so we don't re-embed 16k.
    if "clap" in model_name.lower():
        moved = 0
        for f in EMB_DIR.glob("*.npy"):
            dst = out_dir / f.name
            if not dst.exists():
                f.rename(dst)
                moved += 1
        if moved:
            print(f"Migrated {moved} existing CLAP embeddings into {slug}/")

    todo = [tid for tid in corpus if not (out_dir / f"{tid}.npy").exists()]
    print(f"Embedding {len(todo)} tracks with {slug} ({len(corpus) - len(todo)} cached)")
    if not todo:
        return slug

    device, sr, embed = build_backend(model_name)

    def decode_for(tid):
        wave = decode_audio(AUDIO_DIR / f"{tid}.m4a", target_sr=sr)
        if wave is None or len(wave) < sr:  # need >=1s
            return None
        return (tid, fix_length(wave, sr))

    def save(tid, vec):  # atomic: tmp then rename, so no partial .npy
        tmp = out_dir / f"{tid}.tmp.npy"
        np.save(tmp, vec)
        tmp.replace(out_dir / f"{tid}.npy")

    # Decode (CPU, PyAV releases the GIL) in parallel; embed (GPU) in batches; chunked to bound memory.
    CHUNK = 256
    with tqdm(total=len(todo), desc=f"embed:{slug}") as bar:
        for i in range(0, len(todo), CHUNK):
            chunk = todo[i:i + CHUNK]
            with ThreadPoolExecutor(max_workers=decode_workers) as ex:
                decoded = [d for d in ex.map(decode_for, chunk) if d is not None]
            for j in range(0, len(decoded), batch_size):
                sub = decoded[j:j + batch_size]
                vecs = embed([w for _, w in sub])
                for (tid, _), vec in zip(sub, vecs):
                    save(tid, vec)
            bar.update(len(chunk))
    return slug


def load_embeddings(corpus, slug):
    emb_dir = EMB_DIR / slug
    ids, vecs = [], []
    for tid in corpus:
        p = emb_dir / f"{tid}.npy"
        if p.exists():
            try:
                vec = np.load(p)
            except Exception:  # partial/corrupt (e.g. killed mid-write) — drop, re-embeds next run
                p.unlink(missing_ok=True)
                continue
            ids.append(tid)
            vecs.append(vec)
    return ids, np.stack(vecs).astype(np.float32)


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------
def neighbors(query, ids, emb, k, exclude, dup_thresh=0.99):
    sims = emb @ query
    order = np.argsort(-sims)
    out, chosen = [], []
    for idx in order:
        tid = ids[idx]
        if tid in exclude:
            continue
        # Skip near-identical re-releases / brand-tagged dupes that title-dedup missed
        # (compare the actual audio via embedding cosine — catches re-masters too).
        if chosen and float(np.max(emb[chosen] @ emb[idx])) > dup_thresh:
            continue
        out.append((tid, float(sims[idx])))
        chosen.append(idx)
        if len(out) >= k:
            break
    return out


# ---------------------------------------------------------------------------
# HTML report
# ---------------------------------------------------------------------------
def player(meta):
    return (f'<audio controls preload="none" src="{html.escape(meta["previewUrl"])}"'
            f' style="height:32px;vertical-align:middle"></audio>')


def row(rank, meta, sim, seed_artist=None):
    same = ""
    if seed_artist and _norm(meta["artistName"]) == _norm(seed_artist):
        same = ' <span style="color:#c00;font-size:11px">[same artist]</span>'
    return (f"<tr><td>{rank}</td>"
            f"<td><b>{html.escape(meta['artistName'])}</b> — {html.escape(meta['trackName'])}{same}</td>"
            f"<td>{sim:.3f}</td><td>{player(meta)}</td></tr>")


def write_html(corpus, seed_ids, single_results, centroid_results, out_path, model_label):
    meta = corpus
    ml = html.escape(model_label)
    parts = ["""<!doctype html><meta charset=utf-8>
<title>Throughline — """ + ml + """</title>
<style>
 body{font-family:system-ui,Arial;max-width:980px;margin:24px auto;padding:0 16px;color:#222}
 h1{margin-bottom:4px} h2{margin-top:34px;border-bottom:2px solid #eee;padding-bottom:6px}
 .seed{background:#f6f8ff;padding:10px 14px;border-radius:8px;margin:10px 0}
 table{border-collapse:collapse;width:100%;margin:8px 0 24px}
 td,th{text-align:left;padding:6px 8px;border-bottom:1px solid #eee;vertical-align:middle}
 td:first-child{width:30px;color:#888} td:nth-child(3){width:60px;color:#888}
 .note{background:#fffbe6;padding:12px 16px;border-radius:8px;font-size:14px}
</style>
<h1>Throughline — model: """ + ml + """</h1>
<div class=note><b>How to judge.</b> In each list, how many would you actually <b>keep / want to listen to</b>
(does it sit in your pocket)? The <b>★ centroid</b> list at the bottom is the real test. Open the other model's
file side-by-side and compare the same positions — and eyeball both against Spotify "Song Radio".</div>
"""]

    parts.append("<h2>Single-seed neighbors</h2>")
    for (artist, title), tid in zip(SEEDS, seed_ids):
        if tid is None:
            parts.append(f"<p>⚠️ Could not resolve seed: {html.escape(artist)} — {html.escape(title)}</p>")
            continue
        sm = meta[tid]
        parts.append(f'<div class=seed><b>SEED:</b> {html.escape(sm["artistName"])} — '
                     f'{html.escape(sm["trackName"])} &nbsp; {player(sm)}</div>')
        parts.append("<table><tr><th>#</th><th>track</th><th>sim</th><th>listen</th></tr>")
        for i, (rid, sim) in enumerate(single_results[tid], 1):
            parts.append(row(i, meta[rid], sim, seed_artist=sm["artistName"]))
        parts.append("</table>")

    parts.append('<h2>★ Centroid — the throughline across all 5 seeds</h2>')
    parts.append("<table><tr><th>#</th><th>track</th><th>sim</th><th>listen</th></tr>")
    for i, (rid, sim) in enumerate(centroid_results, 1):
        parts.append(row(i, meta[rid], sim))
    parts.append("</table>")

    Path(out_path).write_text("\n".join(parts), encoding="utf-8")
    print(f"\nWrote {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="tiny run to validate setup")
    ap.add_argument("--max-tracks", type=int, default=20000)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--top-k", type=int, default=TOP_K)
    ap.add_argument("--out", default="results.html")
    args = ap.parse_args()

    CACHE.mkdir(exist_ok=True)
    artists = list(DEFAULT_ARTISTS)
    af = Path("corpus_artists.txt")
    if af.exists():  # your own picks get ADDED to the built-in list
        extra = [l.strip() for l in af.read_text(encoding="utf-8").splitlines() if l.strip()]
        seen = {a.lower() for a in artists}
        artists += [a for a in extra if a.lower() not in seen]
    if args.smoke:
        artists = artists[:4]
        args.max_tracks = 60
        print("SMOKE MODE: 5 seeds + tiny corpus")

    # 1. Resolve seeds
    print("Resolving seeds...")
    seed_ids, seed_meta = [], {}
    for artist, title in SEEDS:
        r = resolve_seed(artist, title)
        if r:
            rec = track_record(r)
            seed_ids.append(rec["trackId"])
            seed_meta[rec["trackId"]] = rec
            print(f"  ✓ {artist} — {title}  ->  {rec['artistName']} — {rec['trackName']}")
        else:
            seed_ids.append(None)
            print(f"  ✗ could not resolve {artist} — {title}")

    # 2. Corpus (cache-aware)
    if CORPUS_JSON.exists() and not args.smoke:
        corpus = json.loads(CORPUS_JSON.read_text(encoding="utf-8"))
        for tid, m in seed_meta.items():
            corpus.setdefault(tid, m)
        print(f"Loaded cached corpus: {len(corpus)} tracks")
    else:
        corpus = build_corpus(artists, args.max_tracks, seed_meta)
        if not args.smoke:
            CORPUS_JSON.write_text(json.dumps(corpus), encoding="utf-8")
        print(f"Corpus: {len(corpus)} tracks")

    # Clean: drop instrumentals / karaoke / MR / live + dedup (seeds always kept).
    corpus = clean_corpus(corpus, seed_ids)

    # 3. Download once (model-agnostic).
    download_previews(corpus)

    # 4-5. For each model: embed (per-model cache) -> search -> write results_<slug>.html.
    #      Comma-separate --model to batch several in one run (e.g. "...clap...,...muq...,...mert...").
    models = [m.strip() for m in args.model.split(",") if m.strip()]
    for model_name in models:
        slug = embed_corpus(corpus, model_name)
        ids, emb = load_embeddings(corpus, slug)
        print(f"[{slug}] {len(ids)} tracks embedded (dim {emb.shape[1]})")
        id_to_row = {tid: i for i, tid in enumerate(ids)}
        valid_seeds = [t for t in seed_ids if t and t in id_to_row]
        seed_exclude = set(valid_seeds)

        single_results = {}
        for tid in valid_seeds:
            q = emb[id_to_row[tid]]
            single_results[tid] = neighbors(q, ids, emb, args.top_k, exclude={tid})

        centroid = emb[[id_to_row[t] for t in valid_seeds]].mean(axis=0)
        centroid = centroid / (np.linalg.norm(centroid) + 1e-9)
        centroid_results = neighbors(centroid, ids, emb, args.top_k, exclude=seed_exclude)

        write_html(corpus, seed_ids, single_results, centroid_results, f"results_{slug}.html", model_name)

    print("\nDone. Open the results_*.html files side by side.")


if __name__ == "__main__":
    main()
