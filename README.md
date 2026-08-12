# Tile Design Similarity Search

A small desktop app: pick a query image, pick a folder, and it finds which
images in that folder share the query's design — both "looks like the same
material" (style match) and "the query is literally embedded in this image,
and here's exactly where" (geometric match).

This is the two-stage pipeline validated by hand on `big_carpet.jpg` /
`small_blue.png`:

1. **Stage 1 — candidate ranking** (runs on every image in the folder)
   - **Gabor filter bank**: an 8-orientation "rose diagram" of which
     directions the veins/grain run.
   - **Gram-matrix texture descriptor**: channel-correlations from a
     `mobilenet_v2` feature layer — the classic Gatys et al. style
     descriptor, robust to *where* in the image things are, sensitive to
     the texture's statistical character (density, contrast, grain).
   - Combined by a weighted cosine similarity into one ranking score.

2. **Stage 2 — geometric verification** (runs only on the top-K candidates,
   configurable, default 15)
   - **SIFT keypoints + RANSAC homography**: scale/rotation-invariant,
     proves or disproves that the query is an actual crop of the candidate.
     Reports inlier count (confidence) and draws the exact bounding box.

## Run it

```bash
pip install -r requirements.txt
python app.py
```

First run downloads the `mobilenet_v2` ImageNet weights (~14MB) via
torchvision — needs internet once, then it's cached locally.

## Reading the timing logs

Every search is instrumented (`timing.py`) and writes:

- **`logs/app.log`** — running log, one line per stage as it completes
  (query descriptor, index build, stage-1 scoring, thumbnails, stage-2
  verification, total), plus a full per-phase breakdown table at the end
  of each run. Also printed to the console if you're running from a
  terminal.
- **`logs/search_<timestamp>.json`** — the same data as structured JSON
  (`stage_times_ms` for the headline phases, `timing_breakdown` for the
  fine-grained one — count/total/avg/max per phase, plus the 5 slowest
  individual calls per phase so you can spot which *specific* image is
  slow, not just which stage).

The app UI also shows a collapsible **Performance** panel above the
results grid after each search, with the same breakdown.

Known bottleneck already visible in the data: `verify_embedding` reloads
and re-runs SIFT on the *query* image for every single candidate unless
called with a shared `query_cache` dict — `pipeline.py` supports that
parameter already, it's just not wired up in `app.py` yet, so the
`verify.sift_detect_query` / `verify.load_query` rows in a report are
currently pure waste (same work repeated N times). Good first thing to
fix once you've got a baseline timing report to compare against.

## Notes

- Descriptors are cached per folder in a `.simsearch_cache.pkl` sidecar
  file, keyed by (path, mtime, size), so re-searching the same folder is
  fast after the first pass. Delete that file (or untick "cache
  descriptors" in Advanced) to force a full recompute.
- Stage 1 alone is a style/family similarity signal — two different tiles
  from the same product line will score high without being an exact crop
  of each other. Stage 2 is what tells you it's *literally* the same
  image data.
- `pipeline.py` has no UI dependency — it's reusable directly (e.g. from
  Pictoria's indexing pipeline) via `compute_descriptor`, `combined_score`,
  `verify_embedding`, `build_index`.
