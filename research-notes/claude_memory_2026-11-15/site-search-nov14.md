---
name: site-search-nov14
description: "11-14 day: site RT113 .67341, RT115 .67313, RT146f .67370 (record), RT120 timeout; fast kernel (fastk v2) confirmed 41-42 min; same-class hold twins predicted two single-block site results in sign and size; next candidate RT150f; agy edits kernel/repack files in place"
metadata:
  node_type: memory
  type: project
  originSessionId: 5dc9a507-00c8-48c7-88ff-87852584a278
  modified: 2026-11-14T16:20:33.062Z
---

2026-11-14 (details: `/workspace/cx/LIBRO_NERO.md` entries "11-14, 10:05" to "13:35 UTC").

- **Site results today:** `RT113` (agy: CT4 mirrored nets in RT105's recipe) 0.67341 in 53m31s; `RT115` (= my RT141 fastk: RT105's CT2 minGRU pair + gate share .85) 0.67313 in 41m46s (-0.00028 vs RT113, same WL5 nets: my r0 choice was wrong, it rested on V2); `RT146f` (RT113 + r3 RG net from teacher CT6, fastk) **0.67370 in 40m47s = record**, 11th place (10th at .67388). `RT120` = TIMEOUT at 61m57s although RT107 with the same cost ran in 49m51s: slow runs (+25-35 %) happen; I had misread it from the leaderboard as "did not beat the record".
- **Fast kernel:** agy's `fastk` v2 (sources md5 5743ef68 / 56dc2701, solution.py 5293f0b4; frozen copy in scratchpad `kv2/`) = same scores to 5 decimals on 937 full V2 sequences, about 38 us/row instead of 47, 41-42 min on the site. Every package now ships as `...f`. **agy edits `agy_exp/mgu16x_fast.c`, `wlob5_fast.c`, `repack_fast_wlob5.py` in place (v3 in progress): after 13:20 UTC the repack tool no longer accepts v2 sources; always check the kernel md5 inside a repacked zip against the site-proven one before handing it over.**
- **Judge that works:** single-block changes judged on HOLD (train period) with fit-only twins of the same teacher class predicted both noise-free site results in sign and size (RT146f +0.00039 predicted / +0.00029 seen; RT115 -0.00023 / -0.00028). V2 was wrong both times. When the two disagree, follow hold; use V2 only to rule out collapses. Multi-block predictions (RT113 vs RT105) transferred only ~25 %.
- **Twins available on r1 (hold `T_NAME`, V2 `NAME`):** `STW5CT2N/CT3N/CT4N_s96`, `STW5CT4N_s197`, mirrored `STW5CT4MN_s96`, `STW5C6N_s96`, GLA `STW5GCT4N_s197`, minGRU `MA15/MA25` x `CT2N/CT4N/C7N`. Findings vs the record's configuration (hold | V2, 1e-4 on the regime): r0 gate partner unmirrored at share .85 +11.6 | +4.3; r1 pair mirrored + unmirrored other seed +17.1 +- 6.2 | +5.5 +- 2.6; mirror alone useless; CT7 (more labels-only share on r0) no gain on hold; no third net or other pair improves r3; r2 pairs not worth the time.
- **Candidates in /workspace:** `submission_RT150f_ct4f_wlob5_r1pair_r3ct6rg_ro50_r0gateU85_fastk_int8.zip` (md5 cd45dc17) = RT146f + both blocks, ~43-46 min, expected +0.0004; `RT151f` (md5 74bd68c8) = r0 block only. The user chose NOT to upload RT150f and asked to keep developing; it was superseded the same afternoon by `RT160f` (regime specialists, see [[regime-specialists-nov14]]). The user uploads at most one package at a time and keeps the rest in reserve. Deadline per the starter pack: Nov 15 23:59 UTC, 5 uploads per day.

- **Evening:** `RT117` (agy, kernel v4) 0.67382 in 44m51s = record (+0.00012 on RT146f). One upload left on 11-14, five on 11-15. See [[regime-specialists-nov14]] for the candidate RT160f.

**How to apply:** propose one block at a time or small bundles supported on hold by same-class twins; never trust V2-only gains; keep packages at <= ~43 us/row old-kernel-equivalent safety (fastk ~38-42). Related: [[two-clean-judges-nov14]], [[wl5-kernel-vnni-selftest]], [[timing-quiet-machine]].
