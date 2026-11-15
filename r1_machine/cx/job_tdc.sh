#!/bin/bash
# 11-10: within-wait TD consistency on label members (LE8T recipe, train-only). Usage: job_tdc.sh NAME seed "extra flags" [waitpid]
cd /workspace/cx; export CX_EVAL_BS=16
N=$1_s$2
if [ -n "$4" ]; then while kill -0 $4 2>/dev/null; do sleep 20; done; fi
K="--addvalid v1 --vrep 0 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 8 --kd 0 --unmix 1 --sside 48 --hier 128 --lr 1e-3 --dist 1.0 --fast 1 --graph 1 --maskw data/train_pm.npy --evals 4"
PY=/venv/main/bin/python; [ -x /workspace/cx_lit_dae_nov09_env/bin/python ] && [ ! -x /venv/main/bin/python ] && PY=/workspace/cx_lit_dae_nov09_env/bin/python
$PY train.py --name $N $K $3 --seed $2 > logs/$N.log 2>&1 && echo "${N}_DONE" >> logs/TDC_queue.status || echo "${N}_FAIL" >> logs/TDC_queue.status
