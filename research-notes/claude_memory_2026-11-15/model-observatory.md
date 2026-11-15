---
name: model-observatory
description: Faithful debugging page of the model (artifact) + viz/ scripts that rebuild it from any checkpoint; findings it surfaced
metadata:
  node_type: memory
  type: project
  originSessionId: 1e9e294c-921e-4cc1-a0d5-a357b0fe0c51
  modified: 2026-10-21T09:33:12.194Z
---

Artifact https://claude.ai/artifact/2vYpWc8XKm5o58GB9huYsa (private). v1 (2026-10-20) was a "spectacular" view with cosmetic distortions; user then asked (2026-10-21) for a TRUTHFUL view to find bugs / dead units / underperformance by eye -> v2 = debugging version on VAlx_s96_last (LX recipe of RT2's B set, trained train+V1x3, V2 clean).

v2 rules (keep them): linear colour scales, ONE shared scale per block (p99.9 or the model's own clamp), out-of-scale cells magenta, NaN red, no per-unit normalisation unless the user toggles it (labelled), no interpolation between rows, min/max envelopes instead of decimation, windows not cherry-picked (rows 0-599 + one random window; per regime one random + the worst V2 sequence), 3D edges only exact direct weights, t-SNE labelled as distorting.

Code: `/workspace/cx/viz/extract.py <ckpt> <out>` (CPU, ~7 min: stats on 160 V2 seqs, 16 windows, chunk-consistency test, saliency, weights), `train_extract.py` (curves + public history list, append new site results), `build.sh [run]` -> `viz/site2/`, page `viz/site2/index.html` (tabs: Controlli auto-checks, Attività raster, Sequenza intera, Prestazioni, Memoria, Dove guarda, Pesi, Rete 3D, Mappa 3D, Addestramento). Artifacts do not serve .bin: data ships as base64 .txt. Republish with every site2 file in `files`.

Findings v2 (VAlx_s96): slow-context EMA|dx| with tau 2048 starts at 0 each sequence (but peer test: cold-start loss is the same without sx, upper bound +0.001 -> low priority) -> 21% of its normal level in rows 0-999, 51% / 71% / 83% in the next blocks (biased for ~4-5k rows = 20-25% of each sequence; tau 256 only first ~1k rows); chunk 1000 vs 137 changes predictions up to 0.0285 (13 of 318k rows > 0.01; suspected unmix one-hot argmax flips from float rounding); d clamp ±5 hits >1% of rows on 59 columns (i1 volumes 3-5%); unmix clamp up to 6.4%; a7 at the ±2.33 limit in 46% of rows; 1 layer-2 unit always rewrites (z>0.999); no dead units, no NaN, no state drift. Related: [[connectome-challenge]].
