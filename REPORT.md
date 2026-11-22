# WNN Alfa Connectome (wnn33) — Technical Report

**Final submission:** `submission_RT125v6_ct7xf_r13tworoutes_soup3_fastkv6_int8.zip` (md5 `89dbc5fc29e824127ec42cf7803e0b42`)
**Public leaderboard:** 0.67419 · **Private leaderboard:** 0.68779 — 5th place

---

## 1. Executive summary

The solution is a **CPU-optimised ensemble of small recurrent networks, distilled from a large ensemble teacher, routed by tick regime and run by hand-written int8 C kernels**.

1. **Exact decoding of the anonymised inputs.** The 112 features are Gaussianised versions of an L11 order book (2 instruments) and trades. Per tick regime, we invert the anonymisation: price levels are recovered as integer half-tick distances and volumes as integer lot sizes, with per-regime quantile tables and an orthogonal 11×11 un-mixing. The network sees both the raw features and the decoded book.
2. **Tick-regime routing.** Each sequence belongs to one of four tick regimes (tick units ≈ .125 / .241 / .469 / .657). The regime is identified from the first 99 rows, without labels, by testing which regime's decoder yields integers. A logistic classifier is the fallback. Each regime gets its own specialised networks.
3. **Students distilled from an ensemble teacher.** We trained large ensembles of label-trained models (minGRU, TCN, LRU, RG-LRU and GLA "WorldLOB" nets), blended them out-of-fold per regime × quote-age bin into a teacher, and distilled them into compact students. Across the competition the teacher was the single biggest lever.
4. **WorldLOB5 student network.** A row-wise order-book front-end (per-side encoders, cross-level convolution, instrument pair features, hazard cues) feeds a 3-block recurrent backbone (RG-LRU or gated linear attention) and a mixture-of-hazards categorical head with two readouts.
5. **Per-regime specialisation, 2–3-seed weight soups, int8 C kernels.** Students are fine-tuned per regime and averaged across seeds. They are quantised to int8 and executed by an AVX2 / AVX-512-VNNI C kernel. This lets 2–4 networks plus a minGRU pair run in about 48 minutes on the 1-vCPU budget.
6. **Two-route r3 readout.** For the large-tick regime (≈45–48 % of the metric), a logistic rule on the sequence's own statistics, evaluated at rows 99/400/1000/3000, selects between a "recent-period" network pair and a "train-period" network pair.

No state is carried across sequences and nothing is learned at test time. Every decision uses only rows of the current sequence (§7).

---

## 2. Problem and data

- Sequences of 20,000 rows × 112 anonymised features: L11 bid/ask prices and volumes for instruments i0 and i1, trade history, and 8 extra columns. Targets t0 and t1 are scored from row 99 onwards with |y|-weighted Pearson correlation. Inference runs on 1 vCPU within 60 minutes, with a 20 MB package limit.
- Key data facts that shaped the design:
  - Labels change only when the i0 quote changes, so they are piecewise constant in event time.
  - There are 4 tick regimes. The large-tick regime (r3, .657) carries ≈45–48 % of the metric weight but is the hardest (Pearson ≈ .43–.49 vs .73–.84 for the other regimes).
  - The validation set is a later time block than train. A train-vs-valid classifier reaches AUC ≈ .98, and the public test behaves like validation. Training on validation data therefore matters (§3.4).
  - Model families have highly correlated residuals (.987–.998), so gains come from better teachers and inputs, not from stacking different families.

---

## 3. Solution architecture

### 3.1 Inference pipeline (`solution.py`)

```
for each sequence (state reset on new seq_ix):
  rows 0..98   → buffered
  row 99       → regime decision (exact-decode integrality test; fallback logistic clf on 448 stats)
               → replay buffer through the selected engine
  rows ≥ 99    → one C call per row:
       side A (r0, r1, r2): WorldLOB5 nets  [+ minGRU pair on r0, quote-age gated]
       side B (r3):         two routes of WorldLOB5 pairs, selected by per-state rule
       prediction p = Σ_nets mw[r] · ( w15[r]·p_y + (1−w15[r])·p_z )
```

| Regime | Networks (pool weight) |
|---|---|
| r0 (.125) | WorldLOB5 RG-LRU specialist (1.0), mixed with a minGRU pair (15- and 25-bin heads). Mixing weight on WorldLOB5 is 0.85 while the i0 quote age is ≤ 100 rows, falls linearly to 0 by 300 rows, then the WorldLOB5 head is skipped. |
| r1 (.241) | 0.5 RG-LRU (mirror-augmented) + 0.5 RG-LRU specialist |
| r2 (.469) | RG-LRU (mirror-augmented) specialist (1.0) |
| r3 (.657), route "valid-like" | 0.65 RG-LRU + 0.35 GLA specialists (readout 0.40) |
| r3 (.657), route "train-like" | 0.45 RG-LRU + 0.55 GLA specialists (readouts 0.68 / 0.72) |

**r3 route selection.** A logistic regression (C = 0.02, class-balanced) on 448 per-column statistics (mean, std, mean |Δ|, change rate) of the current sequence is re-evaluated at rows 99, 400, 1000 and 3000. It was trained to recognise whether a sequence looks like the training period or the later validation period: 5-fold CV AUC 0.906 / 0.936 / 0.956 / 0.970 at those checkpoints. The non-selected pair runs at weight 1e-6 so that its recurrent state stays warm, and is switched off after row 3000. The rule's coefficients are fixed constants in `weights.npz`.

### 3.2 WorldLOB5 network

```
row x(112) ─► [ x | clamp(Δx·dscale) | UnmixQ | exact decode → ticks, lots, quote age ]
  4 × side vector (155) ─ Linear 48 ─┐  RankConv10 (3-tap conv over book levels) ─ 32 ─┐ → z_side (80)
  instrument k: [z_bid, z_ask, z_bid − z_ask, pair_k] ─ Linear+GLU → 128
  [u0, u1, u1 − u0, global(95)] ─ Linear 192 + LN·GLU residual ─ FiLM[regime]
  ─ Linear 192 ─ 3 × [ LN ─ causal depthwise conv(4) ─ CELL ─ + ─ LN ─ GLU MLP ─ + ]
  ─ LN·FiLM[regime] ─ head (W + ΔW[regime])
  ─► 5 hazard components × 2 targets × (15 y-bins + 32 tick-unit bins) + 5 gate logits
```

- **CELL** is one of:
  - `rglru-H192-k4-c1536-g80`: Griffin-style real-gated LRU, 192 channels, per-regime gate bias, forget-gate time constants initialised log-spaced from 1.5 to 1536 rows.
  - `gla-H6-k8-d32-c1536-g60`: gated linear attention, 6 heads × d_k 8 × d_v 32.
- **Parameters:** ≈1.63 M (RG-LRU) and ≈1.60 M (GLA).
- **Head:** a mixture over 5 "hazard" components, gated by the expected time to the next i0 quote change (buckets 4 / 16 / 64 / 256 rows). There are two categorical readouts: a 15-bin head on y and a 32-bin head on y / tick unit. Each prediction is E[y] under the bin distribution, and the two are blended with a per-regime weight w15.
- **minGRU nets (r0):** 2 layers, width 192, a shared side encoder, 15- or 25-bin heads, ≈0.45 M parameters each. Per-spread-state bin-mean tables are used in r0 and r2.

### 3.3 Data preprocessing and features

- **Exact decode.** Features are mapped through Φ, per-regime 100-knot quantile tables and inverse un-mixing matrices. Prices are then rounded to integer half-ticks and volumes to integer lots. 98.9–100 % of rows decode to integers. From the decoded book we derive tick distances, lot sizes and quote age (rows since the i0 best bid/ask last changed).
- **Differences:** Δx is scaled per column by 1/std and clipped to ±5.
- **Bid/ask mirror augmentation** (mirror-augmented nets only): decode, swap bid and ask, re-encode, and swap t0 ↔ t1 in targets and teacher. Probability 0.5, on selected regimes.
- **Row weights:** |y| · (0.1 + M), with the first 99 rows set to zero.
  - On validation sequences, M is the public validation mask.
  - On train sequences, M is the output of a small causal GRU trained to predict the mask (`train_pm.npy`). The scored rows are hidden at test time, so the model never uses M as an input; it only shapes the loss.

### 3.4 Training strategy

**Loss**

L = (1 − weighted Pearson) + 0.1 · weighted MSE + [hzm · CE_marginal + Σ (CE_component + hzg · CE_gate)] + kd · mean( w · (p − p_teacher)² ).

- The categorical cross-entropy terms train the 15- and 32-bin heads and the hazard gates.
- The KD term distils the teacher prediction with per-regime weights `kdreg`.

**Optimiser and schedule**
- AdamW (β = 0.9, 0.999). Weight decay (0.015 for the WorldLOB5 base students, 0.01 for the fine-tuning stages) applies only to linear weights and the per-regime head.
- OneCycle schedule with 5 % warm-up, cosine decay and final divisor 50.
- bf16 autocast. Truncated BPTT over 1000-row chunks of 16 sequences. Gradient clipping at 1.0.
- CUDA graphs capture the full forward and backward pass. For the WorldLOB5 nets the EMA weights are what gets saved (decay 0.995 for base students, 0.98–0.985 for the fine-tuning stages).

**Regularisation**
- Output dropout (0.04 for the WorldLOB5 base students, 0.03 for the fine-tuning stages), weight decay, EMA, early stopping of the teacher members, and multi-seed weight soups.

**Stages for the final networks**
1. **Base students:** WorldLOB5 trained on train + validation (validation repeated 3× for the mirror-augmented nets and the minGRU pair), distilled from the teacher. Several seeds were trained.
2. **F step:** fine-tuning on validation sequences only, for 1.5–2.5 epochs at lr 2–3e-4, with KD weight 60.
3. **Regime specialists:** fine-tuning on one regime's sequences (train + 2× validation). For r0, r1 and r3: KD weight 500 in two stages, lr 4e-4, then lr 3.5e-4. For r2: KD weight 60 in a single stage at lr 3.5e-4. After each stage, two or three seed runs (from 96 / 197 / 300) are averaged into a uniform weight soup. The final soups have 3 seeds for r2 and the r3 RG-LRU, and 2 seeds for r0, both r1 nets and the r3 GLA.
4. **r3 "train-like" route:** specialists trained on train-period r3 sequences only (KD 12–22, 4 epochs). Each is a 3-seed soup.
5. **Quantisation:** in the package, large matrices are stored as int8 in blocks of 64 with an fp16 scale per block. This only reduces the package size; for computation the kernel re-quantises each matrix per output row (§3.7). Small tensors stay fp32. Against the fp16 weights, the maximum deviation is 0.009–0.031 on 300 reference rows.

### 3.5 Teacher (distillation target)

- **Members:** label-trained networks of several families (minGRU, TCN, LRU, WorldLOB RG-LRU / GLA), several seeds each. Early stopping (≈8 instead of 14 epochs) proved important: a single member scored .6895 vs .6809 when trained longer, which we read as memorisation.
- **Blending:** members are combined with simplex weights that maximise weighted Pearson, fitted separately for each regime × quote-age bin. The bins split at 100 rows for r0 and 300 rows for r1–r3. Weights are fitted out-of-fold: weights fitted on half V1 of validation are applied to V2, and vice versa. No sequence's teacher value comes from a blend fitted on that sequence.
- **Generations:** the teacher was improved iteratively (CT2 → CT4 → CT6 → CT7XF). Each generation added stronger members, such as better-performing WorldLOB students used as teacher members, together with cross-fitted validation-adapted r3 nets. On the clean V2 half, the final validation teacher scores 0.7166 overall and 0.484 on r3.

### 3.6 Validation strategy

- **Splits:** train is divided into fit sequences and 400 held-out "hold" sequences. Validation is divided into V1 (936) and V2 (937). Splits are deterministic (seed 0).
- **Clean judges.** A change is accepted only if it improves both:
  - "twin" models never exposed to the evaluated sequences, scored on V2 (recent period) and on hold (train period);
  - a paired bootstrap over sequences, which gives ± intervals in basis points.
- **Rules learned from the public leaderboard:**
  - Public score ≈ honest local score − 0.024.
  - Seed-to-seed noise is about ±0.0005.
  - Gains measured only on the "c1" sub-market of r3 never transferred (five failures), so they were excluded.
  - Re-uploading an identical package with one deterministic change gives a seed-noise-free measurement.

### 3.7 Inference engineering

- Each network is a hand-written C kernel (`wlob5_c.c`, `mgu16x.c`), compiled to a shared library and called through `ctypes` once per row.
  - Weights use two int8 layouts. In the package they are stored in blocks of 64 with fp16 scales, only to reduce its size. At load time they are expanded to fp16, and the kernel re-quantises each matrix to int8 with one scale per output row for computation.
  - Activations are quantised on the fly for each matrix product: int16 in most layers, 7-bit unsigned after LayerNorm in the WorldLOB5 blocks. Other operations run in fp32.
  - AVX-512 VNNI is used where available, with an AVX2 path that gives bit-identical integer dot products.
  - If the shipped `.so` fails its self-test against stored reference outputs, the package compiles itself with gcc.
- Speed:
  - ~52 → 38 µs per row for the minGRU pair with hybrid int8 (vs fp16).
  - The final package runs at ≈45.9 µs per row, ≈47.8 minutes for the full test.
- A parity bug was found and fixed: the RG-LRU gate was rounded to bf16 in training but evaluated in fp32 in C. Fixing it raised train–kernel parity from .991 to .99998 and gave **+0.0026** on the public leaderboard.

---

## 4. Key boosters

Impacts are public-leaderboard (PUB) deltas between consecutive packages unless marked LOC (local validation).

| # | Booster | Evidence of impact |
|---|---|---|
| 1 | **Ensemble teacher + distillation**, with ever-stronger teachers (early-stopped members, cross-family members, out-of-fold blending per regime × age bin) | ≈ +0.011 LOC vs no KD. Without KD, students collapse (V2 .6625 vs .6948). Teacher upgrades on the site: RT29 +0.0014, RT98 +0.0014, RT113 +0.0005. |
| 2 | **Exact decoding of the anonymised order book** (integer ticks / lots, quote age) as network input and as regime detector | Learned volume un-mixing +0.0012 PUB, then the exact decode +0.0008 PUB (RT85). Members +0.0017 LOC (r0 +0.0036). |
| 3 | **WorldLOB student architecture** (order-book front-end + RG-LRU / GLA backbone + hazard-mixture head) | RT93a +0.0005, RT98 +0.0014 (with teacher), RT102 +0.0011 PUB. RG+GLA pair +0.0026 ± 0.0006 LOC over the previous generation. |
| 4 | **int8 C kernels**, which fit larger and more numerous networks in the 60-minute budget, plus the gate-parity fix | Same score at −30 % time (RT80). Gate-parity fix +0.0026 PUB. Earlier, moving from ONNX to a C kernel enabled the jump to the minGRU pair. |
| 5 | **Training on validation data + valid-only F step + per-regime specialists** | Valid ×3 + F step: +0.0020 PUB. Regime specialists: +0.0004 PUB (RT174f), +15–18 bps on clean judges. |

Overall progression on the public leaderboard: organiser baseline 0.5935 → first distilled GRU 0.6563 → minGRU 0.6616 → C kernel + learned volume un-mixing 0.6628 → training on validation + recency-aware teachers 0.6662 → early-stopped teacher 0.6680 → exact decode 0.6694 → WorldLOB nets 0.6727 → new teachers + specialists 0.6742.

---

## 5. What didn't work

| Approach | Result |
|---|---|
| Transformers as members | −0.0040 / −0.0033 LOC vs minGRU |
| Wider / deeper models (H320×2, H192×3, width 256, 4 layers, 12 epochs) | No gain, or +0.0003 at +40 % inference cost |
| Newer front-ends (WorldLOB6/7/8) and GatedDelta cells | −2.6 to −10.7 bps on hold vs WorldLOB5 |
| LRU members routed to the "c1" r3 sub-market | +0.0017 LOC but −0.0005 PUB; five c1-only gains failed on the site |
| Bid/ask mirror augmentation as a general booster | +0.0015 LOC for students, ≈0 PUB (kept only as diversity in some specialists) |
| Teacher-only changes without changing the shipped students | e.g. +0.0009 teacher-level LOC → −0.00002 PUB |
| Fine-tuning on validation labels without KD | −0.0114 PUB |
| Higher KD weight / longer distillation on a clean teacher | +2.4 ± 10.4 bps V2, −26.7 bps hold |
| Within-sequence online adaptation / recalibration / per-sequence head adaptation | ≤ +0.0005 LOC, recalibration strongly negative |
| Prediction smoothing / "holding" predictions | Smoothing harmful; holding −0.136 |
| Tabular stackers (LightGBM on 97 causal features, kNN) | ≤ +0.0002 |
| Optimisers (Lion, schedule-free), SWA, mixup, data pruning, time-warp, random windows | Neutral or negative (random windows −0.0014 PUB) |
| Period embedding (train vs validation flag) | Monotonically worse on V2: it learned noise, not period shift |
| Removing the front-end from large-tick students | −0.0010 PUB |
| Tuning on in-sample hold data | −0.0010 PUB |

---

## 6. Reproducibility

`bash repro/train.sh` runs the full pipeline from the raw parquet files to the submission zip. The README in `repro/` has the stage table, the environment (Dockerfile, pinned requirements) and every script. The pipeline was run on 1 machine with 4× RTX 4090 in about 11 hours. In that run two jobs (the final fine-tuning of the two minGRU nets, `MA15CT4F_s96` and `MA25CT4F_s197`) failed and were rerun separately; all other jobs completed in the main run.

**Pipeline stages**
1. Data conversion, mask model and decode tables.
2. 17 label-only teacher members.
3. Teachers CT2 → CT4 → CT6.
4. Base students, the 16 Gen-2 train-only soups and the Gen-7 teacher CT7XF.
5. Gen-7 F step, regime specialists and soups.
6. int8 packaging.
7. Evaluation.

**How the commands are rebuilt.** Each training command is copied verbatim from the `Namespace(...)` line of the original log of that run. Only file locations change.

**Determinism checks**
- The data arrays regenerated from the raw parquet files have the same SHA256 as the files used during the competition. So do the per-sequence tick units, the r3 cluster labels and the GPU-trained mask model output.
- Of the 17 retrained label-only members, 16 have an archived log: 14 reproduce the original validation scores to every printed digit and the other two (`WL4P_s197`, `WL5GV1_s96`) differ by at most 1e-5.
- Two of the retrained members were compared with the archived checkpoints: their weights are bit-identical (RTX 4090, torch 2.14.0+cu130).

**Result.** Both packages were evaluated with the official metric on V2, which is in-sample for both because the production nets train on all of valid:

| Package | V2 |
|---|---|
| Rebuilt package | 0.71914 |
| Shipped package | 0.72016 |

**Parts of the original chain that could not be rerun exactly**
1. The oldest teacher generation (minGRU/TCN/LRU ensembles and WorldLOB2/3 members, whose checkpoints were lost with temporary storage). In the reproduction, the WorldLOB4 member ensemble takes the place of the CT2 level. All later teacher formulas and weights are the original ones.
2. Decode tables are recovered from the shipped package; this is verified bit-exact by re-packing. The minGRU volume table is recovered only to float32 precision.
3. A few recipes had no archived log and were rebuilt from their launcher scripts:
   - the second fold of three cross-fitted r3 nets;
   - seven train-only soup families.
4. The train side of the CT7XF teacher is taken to be CT6, because no builder for that file was archived.

These likely account for the −0.0010 gap in V2.

---

## 7. Compliance

- **Data:** only `train.parquet` and `valid.parquet` were used. There is no external data and no pre-trained model.
- **Per-sequence decisions:** every decision uses only rows of the current sequence. This covers the regime routing, the r3 route selection and the quote-age gate. All parameters are fixed constants in `weights.npz`, and all state is reset whenever `seq_ix` changes.
- **No cross-sequence information:** nothing is carried between sequences and nothing is learned at test time. We noticed that some sequences chain end-to-end in time, and deliberately did not exploit it.

## 8. Development process

The solution was developed by the author directing AI coding agents (Claude Code) on rented GPU machines (RTX 4090-class). The author set the strategy, chose which experiments to run and which packages to submit, and validated the results.
