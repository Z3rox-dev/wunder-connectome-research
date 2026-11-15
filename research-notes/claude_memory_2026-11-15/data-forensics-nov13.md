---
name: data-forensics-nov13
description: "11-13: site record RT102 r3pair .67274; how the data were collected (exact time gaps, r3 two-message zig-zag, order-by-order book) and the three leads closed with data; fp16/float32 trap for WorldLOB6 change flags"
metadata:
  node_type: memory
  type: project
  originSessionId: 2ce6de62-abc9-4ab8-8884-4169b7eae2ad
  modified: 2026-11-13T09:00:58.000Z
---

**Site (user, 2026-11-13 ~08:55 UTC):** `submission_RT102_wlob5_r3pair_int8.zip` = **0.67274** in 43m46s (650 MB), new record, +.00112 over RT98 (.67162). Layout: r0 minGRU pair (CT2), r1/r2 one mirrored WL5, r3 .55 WL5 + .45 WL4. Zen-4 time forecast was 44.5 min.

**The user asked (11-13 ~08:20 UTC) for new architectures / paradigm changes / more feature engineering and a deeper reverse-engineering of how the organisers built the data.** What that pass found (details in /workspace/cx/LIBRO_NERO.md, entries of 11-13 09:00 UTC; scripts `r1:/workspace/cx/{ob0,ob1,qcpair,chgmis,lvl8,sel5,boot2,boot3}.py`, main scratchpad `fz/t1-t4.py`):

- **Time gaps between rows are exact integers** (a0 decode, `qt4/dt_map_r*.npz`); rows are single feed messages. r3 gaps cluster at 8-9 units (same packet), ~40, 50-72, **110-122 (80-85% are i0 quote changes)**, 161, 201, 241; no absolute periodic clock. All of it is only visible after the fact: no causal use.
- **r3 price zig-zags between two adjacent levels**: ~2100 one-tick moves per sequence, each arriving as two messages (one side, then the other ~114 time units later); the labels only see exits from the band (40-75 swings per sequence). a6 "quote events" are ~96% zig-zag noise.
- **The r3 book can be rebuilt order by order** (88% of cancels match the exact size of a tracked add; typical sizes 5/10/40/100/20/1 lots; 98% of emptied levels held one order). **But it adds nothing to the metric**: r3 nil even on binary targets; r0/r1 gain 1% log-loss on binary targets and ZERO in score units (regularised corrector `sel5.py`: r0 -.0004 +- .0003, r1 +.0002 +- .0003). Closed.
- **Scoring mask is not physical-time sampling** (P(scored) does not rise with the row's dwell time); in exact traces it flips with single 1-10 lot orders. A mask oracle is worth little, not pursued.
- **Trap for WorldLOB6** (agy's `models_v6.py` line 530, `chg = max|x_t - x_{t-1}| > 1e-6`): training reads fp16, the site passes float32. Rows "unchanged" in fp16 but "changed" in float32: r0 0.37% overall, **11.9% at >= 1000 rows since the last quote change**; r1/r2 <0.1%; r3 none. Fix: compute change flags on fp16-rounded inputs at inference too (the fp16 array is exactly float16(parquet)). Posted to PLAN 08:55Z.

**Why:** these were the last unexplored structures of the data; nobody should redo them.
**How to apply:** on small ticks never trust a binary-target log-loss gain: confirm in score units with `sel5.py`. For any new hard flag in a model front-end, check train (fp16) versus site (float32) with `chgmis.py`-style counts before a kernel is built. Related: [[student-level-judge-nov12]], [[exact-volume-decode]], [[wl5-kernel-vnni-selftest]].
