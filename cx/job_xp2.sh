#!/bin/bash
# 11-10: exact decoded quote paths of BOTH instruments as member inputs (CX_XPATH=2), LE8T recipe, train-only. Usage: job_xp2.sh seed [waitpid]
cd /workspace/cx; export CX_EVAL_BS=16
if [ -n "$2" ]; then while kill -0 $2 2>/dev/null; do sleep 20; done; fi
K="--addvalid v1 --vrep 0 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 8 --kd 0 --unmix 1 --sside 48 --hier 128 --lr 1e-3 --dist 1.0 --fast 1 --graph 1 --maskw data/train_pm.npy --evals 4"
PY=/venv/main/bin/python; [ ! -x $PY ] && PY=/workspace/cx_lit_dae_nov09_env/bin/python
N=XP2_s$1
CX_XPATH=2 $PY train.py --name $N $K --seed $1 > logs/$N.log 2>&1 && echo "${N}_DONE" >> logs/XP2_queue.status || echo "${N}_FAIL" >> logs/XP2_queue.status
