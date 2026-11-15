# LE8T cache numerical audit, 2026-11-09 UTC

The existing checkpoint is consistent with the historical cache. The dominant
difference in the new evaluator is caused by changing inference chunks from
5,000 to 1,000 rows. It first appears inside the Unmix matrix multiplication,
before any recurrent state is involved.

`eval_mix.py:get` reads `runs/{name}.pt`, not `_last.pt`, and creates
`/dev/shm/q_{name}.npz` using batch 32 and the `common.predict` default chunk
5,000. The cache contains no execution metadata, so its exact historical
FASTSCAN environment cannot be certified. The four available checkpoint
histories agree with cache V1/V2 metrics within 1.49e-5; see
`../nov09_pipeline/baseline_provenance.json`.

The numerical probe fixes checkpoint LE8T_s300 and sequences [0, 2, 1, 3], one
from each regime. It changes arithmetic only, never targets or checkpoints.

| Configuration | Prediction RMSE versus legacy cache | Scored RMSE | Sample score |
|---|---:|---:|---:|
| Legacy cache | 0 | 0 | .709148974 |
| FASTSCAN1, chunk1000, bs4 | .0309996 | .0235145 | .710120970 |
| FASTSCAN0, chunk1000, bs4 | .0310214 | .0235213 | .710147974 |
| FASTSCAN1, chunk5000, bs4 | .00100288 | .00085639 | .709152324 |
| FASTSCAN0, chunk5000, bs4 | .00171609 | .00149741 | .709181393 |

These four-sequence scores diagnose numerical provenance; they do not rank
models or establish expected competition gains.

Tracing the first 1,000 rows of a 1,000-row versus 5,000-row forward shows:

- The nonlinear transform `g(z)` is bit-identical in all four Unmix blocks.
- Under bf16, its following `g @ W.T` differs with shape: RMSE .425–.541 and
  maximum 2–4 in decoded, unnormalized units. Subsequent differences and hard
  one-hot event selection amplify this: 2.77–4.32% of one-hot components differ.
- Under fp32, matrix multiplication differences shrink to roughly 1e-5 RMSE.
  Only two of 176,000 one-hot components differ across the four blocks.
- Full model output RMSE between chunks across the first 5,000 rows is .030025
  with bf16, .001421 with Unmix alone in fp32, and .000407 with full fp32.
- The divergence exists before a chunk boundary is reached, excluding carried
  recurrent state as its cause. Changing FASTSCAN alone is much smaller.

The exact CUDA matrix multiplication algorithm responsible was not instrumented.
The residual cache mismatch may include batch-shape arithmetic and fp16 storage;
no exact bitwise cache parity is claimed. In particular, the fresh four-model
own-versus-legacy ALL score cancellation to 6.99e-6 does not establish per-model
numerical equality.

The homogeneous MASK4 versus LE8T4 comparison remains valid at the common fresh
settings: export delta ALL +.00042412, V2 +.00056672, V2_clean737 +.00036801,
paired sequence bootstrap clean CI [-.00076050, +.00131406]. See
`../nov09/results/baseline_precision_comparison.json`. This provides no confirmed
gain of .002. No inference is made about an fp32 eight-model control because
checkpoints 700–1000 are unavailable.

Reproduce from `/workspace/cx` with the existing venv and one CPU thread:

```sh
env TORCH_NT=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 /venv/main/bin/python handoff/nov09_eval/probe_cache_numerics.py
env TORCH_NT=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 /venv/main/bin/python handoff/nov09_eval/probe_chunk_origin.py
env TORCH_NT=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 /venv/main/bin/python handoff/nov09_eval/probe_unmix_shape.py
```

Corresponding JSON files: `cache_numerics.json`, `chunk_origin.json`,
`unmix_shape.json`. Sources, legacy caches, checkpoints, and core are untouched.
