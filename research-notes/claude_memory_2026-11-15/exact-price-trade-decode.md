---
name: exact-price-trade-decode
description: "11-10 exact decode of the PRICE block (10 level distances + mid echo per side) and of traded volumes; tables runs/qpx.pt, UnmixQ variants 4/5/6; site RT85 .66943"
metadata:
  node_type: memory
  type: project
  originSessionId: e286fa8a-4cbd-460c-96ef-38002a7b8a8c
  modified: 2026-11-10T14:40:06.115Z
---

Continuation of [[exact-volume-decode]] (same day, 2026-11-10). Details: /workspace/cx/LIBRO_NERO.md entries of 11-10 14:40 UTC; code `cx/qt2/` (prices), `cx/qt3/` (trades, by a subagent).

**Site verdict for the volume decode:** RT85 (A side with exact volume decode) = **0.66943** (37m27s), +.0008 over RT84xa .66864, rank 29 (20th .6702, 10th .6734, 1st .6766 on 11-10). Member-level gains on small ticks transfer at roughly 1/3.

**Common generative scheme of every block (organisers):** raw integer quantity at row t plus its one-row difference ("echo"), orthogonal rotation, then a 100-quantile map per regime and per block (piecewise linear in p = Phi(z)*99, knots at integers).

**Price block (cols 0-21 i0, 52-73 i1):** one map per regime for the 22 columns (same for i0/i1); base state sits on atoms (plateaus), so every event crosses bins and the volume method fails. Sources per side = integer lattice: 1 echo source (mid change of the row in half ticks, same on both sides) + 10 level distances from the mid in half ticks, rank ordered (base 1,3,...,19; best distance = spread in ticks). One additive constant per regime. Exactness on fresh fp32 valid rows: r0 99.98%, r1 100% (all 22 coordinates integer, tails included), r2 99.1% of body rows, **r3 only approximate** (too few states). Method: fit the map from echo transitions with the echo vector w taken from r0 and held fixed, then lattice snapping, then tails by 1-D integrality search.

**Trade block:** volume half (cols 48-51, 100-103) exact: orthonormal 4x4, sources (X1(t), X1(t-1)-X1(t), X2(t), X2(t-1)-X2(t)) integer lots per side, "no trade" = big atom. Price half (cols 44-47, 96-99) NOT solved.

**Code:** `common.UnmixQ` variant (cfg `qtd`, env `CX_QTD`): 1 volumes, 4 volumes+prices (+40 inputs), 6 volumes+trades (+10), 5 all. Tables `runs/qtd.pt`, `runs/qpx.pt`.

**Trap (mine):** the tables are non-persistent buffers loaded from file at model build, so a checkpoint silently depends on the table file. Never overwrite `runs/qpx.pt` / `runs/qtd.pt` once a model was trained with them; write improved tables under a new name.

**Open leads (from the 11-10 audit of the libro, recorded there):** bid/ask mirror augmentation (decode, swap sides, re-encode; needs the trade price half and extras a0-a7), r3 "information limit" re-test with exact integer queues, i1-i0 basis in ticks. Another session of the user (workspace-65) took extras a0-a7 and an independent audit of the volume decode (`cx/qt4/`).

**How to apply:** before proposing any decode/unmix idea read the 11-10 LIBRO entries; exactness criterion is integrality of decoded values, never "dominance". Related: [[libro-nero]], [[connectome-challenge]].
