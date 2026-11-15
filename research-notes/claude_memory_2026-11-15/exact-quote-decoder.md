---
name: exact-quote-decoder
description: "11-10 exact i0/i1 quote-move decoder, i0~i1 co-movement correction, and the leads it closed (exact path inputs, TD distillation)"
metadata:
  node_type: memory
  type: project
  originSessionId: e286fa8a-4cbd-460c-96ef-38002a7b8a8c
  modified: 2026-11-10T00:15:21.012Z
---

Findings of the 2026-11-10 session (details in /workspace/cx/LIBRO_NERO.md, section "2026-11-10").

- **Exact quote-move decoder**: MLP on [price block at row t, at row t-1] (44 inputs) -> (dask, dbid) in ticks, trained only on "clean" events (exactly one target label changed). 99.2-100% exact on held-out valid. Weights `runs/xdec_w512.pt` (a6 events only) and `runs/xdec2_w512.pt` (all price-block change rows, outputs (0,0) on echo rows). In `common.py` behind `CX_XPATH=1`.
- **i1 uses the same price-block encoding as i0**, so the decoder applies to i1 (cols 52-73). With exact moves i0 and i1 co-move strongly on small ticks (corr .77-.87 on 200-2000-row windows) and i1 leads; the old "i0/i1 uncorrelated" notes were artefacts of invalid decoders. The model already uses it: linear correctors with exact i0/i1 path features on top of the ensemble add nothing.
- **Closed this session**: exact path as member input (XP, 4 seeds: ensemble .6931 vs LE8T .6932/.6933); TD distillation `train.py --tdkd m` (students worse, -.003 to -.010 at mid-training).
- The gaussianisation is one pooled QuantileTransformer, not per instrument pair; the price lattice is static across periods.
- **Why:** the user asked for improvements beyond earlier agents; these are the verified results so nobody repeats them.
- **How to apply:** read the LIBRO_NERO 11-10 section before proposing decode, i1/lead-lag, or bootstrapped-target ideas. Related: [[connectome-challenge]], [[libro-nero]], [[eval-oom-three-jobs]].
