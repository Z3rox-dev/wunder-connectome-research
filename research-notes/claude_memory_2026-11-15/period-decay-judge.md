---
name: period-decay-judge
description: "REFUTED on site (RT77 -.001). Hold->valid \"period decay\" judge (eval_hv.py) and the B-side front-end finding that produced RT77/RT78/RT79 (2026-11-05/06)"
metadata:
  node_type: memory
  type: project
  originSessionId: 2873ed23-ad53-4fc5-ba56-4bb5d0505cc6
  modified: 2026-11-06T16:37:13.997Z
---

New local judge built 2026-11-05: `/workspace/cx/eval_hv.py NAME=ck1,ck2 ...` scores TRAIN-ONLY checkpoints (never trained on the 400 'hold' train seqs, i.e. default `fit` subset, NOT `--subset data/subset_all.npy`) on hold (same period as train) vs all valid (next period). A component whose gain shrinks hold->valid is expected to shrink again valid->test.

Key results (details in [[libro-nero]] entries 2026-11-05/06):
- Whole pipeline loses ~40% of its gain over a simple GRU per period step (~.004 on site = our extra transfer penalty vs the official baseline, -.0298 vs -.0236).
- unmix + side/hier encoders ("front-end"): on large tick (r3, side B) +.0012 hold -> -.0008 valid at student level; on r0 it GROWS (+.0012 -> +.0030). So: drop front-end on side B only.
- Readout temperature, refreshed bin tables, regression head mix, slow context --sx on r3, 14 vs 8 epochs: all <= +.0003.

Packages built (all = RT70a with only side-B students changed, kernel = RT70a mgu16x.c + no-encoder slow-context branch, packer scratchpad knu/pack_nu.py): RT77 (2 of 3 B no-front-end), RT78 (all 3), RT79 (4 B, ~53 min site, timeout risk). SITE RESULT 2026-11-06: RT77 = 0.66755 (−.0010 vs RT70a .66854) → judge REFUTED on side B (front-end must stay); RT78 TIMEOUT 61m56s although locally faster than RT77 (48m) → site timing varies ±25%. RT79 dead.

**Why:** was meant as a side-B site predictor; the site refuted it (RT77). Do not use it to drop components.
**How to apply:** hold->valid trend is NOT a site predictor (RT77); keep packages ≤ ~45 min estimated (final re-score is a re-run, see rules.md); never let `pgrep -f`/`pkill -f` patterns match the waiter's own command line (anchor with `^/venv/main/bin/python train.py` or `^/bin/bash ./job.sh`); max 3 concurrent graph training jobs on main (24 GB GPU OOMs at eval with 4).
