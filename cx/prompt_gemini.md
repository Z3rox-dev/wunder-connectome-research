You are a senior quantitative ML researcher. I need genuinely NEW ideas for a forecasting competition where my team seems to have hit a plateau. Please read everything first: the list of things already tried is long and measured, and I need ideas outside it, or a convincing argument that a specific variant of a closed idea is different.

## The task
- **Competition:** Wunder Fund "Alfa Connectome" (wundernn.io). Each sample is a sequence of 20,000 rows × 112 anonymized features from two instruments' limit order books.
- **Prediction:** two targets (t0, t1) for every row ≥ 99, made strictly causally (row by row, using only past rows of the same sequence).
- **Independence:** sequences are independent. Carrying state across sequences or joining them is forbidden.
- **Features:**
  - Cols 0–51: instrument i0 (the target instrument): 22 price columns, 22 volume columns, 4 trade-price columns, 4 trade-volume columns.
  - Cols 52–103: same layout for a second instrument, i1.
  - Cols 104–111: 8 extras. a0 is log Δt; a2/a3 are activity intensities; a5 is the time since the last i0 trade; a6 is the time since the last i0 quote change; a7 is a burst counter.
  - All columns are rank-gaussianized. Within each 11-column group the book levels are linearly MIXED (not one level per column). No absolute price level survives. We recover approximate queue sizes with a learned unmixing matrix ("unmix").
- **Labels:** t0 = F − ask, t1 = bid − F, where F is a future reference price of i0 (path-dependent, zigzag-like).
  - They change ONLY on rows where i0's quote changes (about 13% of rows) and are constant in between.
  - Values are integer multiples of a per-sequence tick unit. Only 4 units exist (0.125, 0.241, 0.469, 0.657), detectable from the first 99 rows with 99.8% accuracy.
  - In the largest-tick class, sign(t0 − t1) equals the direction of the NEXT i0 quote change for 97% of the metric weight.
- **Metric:** a global |y|-weighted Pearson correlation, averaged over t0 and t1.
  - Targets and predictions are clipped to ±2. Weights are |clip(y)| times a hidden "scored" mask covering ~9.5% of rows.
  - All scored rows of all sequences are pooled into one correlation.
  - The scored mask depends only on the features, but it is not given at test time; a predicted mask reaches AUC ~0.9.
  - Rows with y = 0 have zero weight. The metric-optimal point prediction from a predicted distribution is E[|y|·y] / E[|y|].
- **Inference limits:** 1 CPU core, 16 GB RAM, 60 minutes for the whole test (39.4M rows, about 90 µs per row including the scorer).
  - Our C kernel costs about 21 µs per row for each minGRU model (2 layers, width 192).
  - So a package holds at most about 2–3 small recurrent models per row.
- **Data periods:**
  - Train: 10,607 sequences from an older period. A domain classifier separates train from valid at AUC 0.95–0.99.
  - Valid: 1,873 sequences from a newer period, with labels; using valid for training is allowed.
  - Test: a later period. The public leaderboard is a sample of the test; the private board is a separate hidden set.
  - Public score ≈ local valid score − 0.030 for every model of ours, uniformly across tick classes (checked with probe submissions). The organizers' baseline GRU drops by 0.024.
- **Composition:** the largest-tick class (0.657) carries ~47% of the metric weight but reaches correlation only ~0.44; the other classes reach 0.74–0.81.

## Where we are
- **Our score:** best public score 0.6683. Local full-valid score for train-only models: 0.691 for a single model, 0.694 for small ensembles.
- **Leaderboard:**
  - #1 is 0.6759 with only 9 submissions.
  - #2 to #9 are at 0.672–0.675 with 65–255 submissions each, and include veterans of earlier Wunder contests.
  - About 33 entries are at ≥ 0.668.
- **Our current pipeline:**
  1. Label models: minGRU, 2 layers, width 192. Inputs are raw features + clamped scaled differences + unmixed volumes, through structured per-side encoders. The head is categorical (15 bins over ±2), read out as E[|y|y]/E[|y|]. Loss is |y|-weighted CE + correlation + small MSE. Rows are weighted by predicted P(scored) + 0.1. Training is early-stopped at 8 epochs (14 epochs memorizes noise). Valid sequences are repeated ×3 in training.
  2. Teacher = ensemble of 6–10 label models. For the large tick it adds causal TCN and diagonal complex LRU members.
  3. Students: same minGRU, distilled from the teacher (KD weight 30), 14 epochs, then a 3-epoch fine-tune on all valid with KD at lr 2e-4.
  4. Routing by tick class: side A = 2 students (small ticks); side B = 3 students from two teacher lineages (large tick).

## What gained (with measured size)
- KD from an ensemble teacher: +0.011.
- Early stopping of label models: +0.004.
- Categorical head + metric-optimal readout: +0.003.
- Mask-weighted loss.
- Unmixing of volumes and hierarchical/side-shared encoders: about +0.001 each.
- minGRU over GRU/LSTM: +0.002.
- Training on valid ×3 plus a final valid fine-tune: about +0.002 on the public board.
- Mixing teacher lineages on the large-tick side.

## What we tested and closed (all measured; most with ≥4 seeds against an 8-seed control pool; the noise SD for a 4-model ensemble is 0.0003)
- **Architectures:** GRU, LSTM, wider or deeper models, transformers (small, causal), TCN as the main model, LRU, S6/Mamba-style selective SSMs, gated linear attention, hybrids. Also continuous-time decay, BatchEnsemble, learned initial state, a dual-clock minGRU (some units updating only on quote-change events: worse), explicit tick-class conditioning (FiLM: null), conv inside the cell, multi-head readouts, finer or tick-integer bins.
- **Features:** slow EMAs (row or event clock), path signatures/Lévy areas, causal ranks, integrated mid-price paths, order-flow imbalance, explicit queue-race features, time since events, deltas since the last event, exact float32 volumes, decoded spread, i1 lead-lag. All were null or negative; the network already extracts them.
- **Losses and targets:**
  - Direct Pearson loss (much worse).
  - |y|^p weighting with p ≠ 1, target clipping, HL-Gauss soft targets.
  - Auxiliary targets: next-quote-change direction, time to the next change, the other instrument's labels.
  - Look-ahead teacher soft labels (Rao-Blackwellized targets from a model that sees the next 5 or 25 rows). Locally +0.0015 for single models; on the public board 0.
  - GroupDRO, per-sequence correlation losses.
- **Data use:**
  - Valid repeated ×5 or ×10 (worse); per-domain or importance weighting; DANN; curriculum by tick class; recency within valid (it can't be ordered); pruning hard sequences; weighting hard sequences.
  - Using instrument i1's sequences as extra training data with reconstructed labels, in mixed, curriculum and pretrain-then-finetune forms. It helps the 0.241 class, hurts the 0.125 class, and is net 0.
  - Random windows, time warp, mirror bid/ask, scale jitter, mixup, input noise, feature dropout. Self-supervised pretraining (predicting future feature deltas).
- **Distillation variants:** patient/longer, born-again generation 2, OOF teachers, Hydra heads, function matching, more students, students from disjoint teachers.
- **Post-processing:** recalibration (per-class affine adds only +0.0003), temperature, smoothing, per-sequence scale or level prediction (an oracle gives +0.019 but it can't be predicted causally), online adaptation within the sequence using past labels once they are revealed (≤ 0).
- **Optimizers and schedules:** Lion, schedule-free, betas, SWA, WiSE-FT interpolation and extrapolation.
- **Boosting:** LightGBM on 300–400 causal features as a stacker or residual model: no residual signal.
- **Independent check:** two independent agents rebuilt solutions from scratch without seeing our work. They reached 0.689 (and rediscovered the same categorical-readout trick) and 0.673 (event-time GBDT + event-clock GRU). Both scored below us and added nothing in a blend.

## Diagnostics we have
- **Look-ahead oracles:** a model seeing 5 future rows gains only +0.017; with 50 future rows teachers reach about 0.89.
- **Where the large tick loses:** long quiet periods with full queues on both sides, where next-move direction is only 52–56% predictable and even the 5-row oracle gains just +0.014.
- **Ensemble halves:** two disjoint ensemble halves agree at 0.9985 correlation, so the variance ceiling of our class is about +0.001.
- **Residual models:** they find nothing.
- **Learning curve:** halving the training data costs −0.003 on ensembles, so doubling the data is worth about +0.003 at member level and about +0.001 after distillation.
- **Local vs public:** local gains transfer to the public board about 1:1 on the small-tick side when judged in-period (train + V1×3 → V2). On the large-tick side, local gains have NEVER transferred: 1 of 8 kept its sign. Gains concentrated in one sub-market state of the large tick (an "active i1" state) always vanish on the test.

## What I want from you
Our diagnostics only measure errors relative to our own model class. A bias shared by all our models would be invisible to them. Give me **8–10 concrete hypotheses** for a lever worth **+0.003 to +0.007**. Rank them by your honest probability. Each must be structurally different from everything listed above; if it is a variant of something listed, explain precisely why that variant should behave differently.

For each hypothesis give:
1. the mechanism, i.e. what information or inefficiency it exploits and why our setup misses it;
2. the expected size and where it would show (which tick class, or which situation such as time since the last quote change);
3. a cheap falsification test: ≤ 2 GPU-hours on one RTX 4090, judged on a held-out half of valid with train + other-half-valid training;
4. whether it fits the inference budget (1 CPU core, ~90 µs/row for the whole package).

Also point out any **methodological blind spot** you suspect in how we judge ideas, train, or use the data. Then tell me what you would do first if you had 10 days and 2 GPUs. Be concrete, skip generic advice ("try more features", "tune hyperparameters"), and say so if you think the gap is mostly luck or public/private noise.
