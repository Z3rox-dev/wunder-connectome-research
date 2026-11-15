#!/bin/bash
# After SIG: causal within-sequence rank features (CX_RANK=1: mean sign(x_t - x_{t-k}), k=1..32 and 8..256 step 8, all 112 raw columns -> 224 dims
# into the slow-context projection), label members train-only s700-1000 vs LE8T. Marker X_RANK_DONE / X_RANK_FAIL.
cd /workspace/cx
until grep -qxE "X_SIG_(DONE|FAIL)" logs/queue_lab.out; do sleep 60; done
CX_RANK=1 bash job_x.sh RANK "" 700 800 900 1000
