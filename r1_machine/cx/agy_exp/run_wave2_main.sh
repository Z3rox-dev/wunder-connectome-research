#!/bin/bash
set -e
cd /workspace/cx
export TORCH_NT=6
export CX_EVAL_BS=16
PIDS=()
for s in 96 197 300; do
  /venv/main/bin/python3 -u /workspace/cx/agy_exp/train_wlob2.py \
    --name WLOB2R_s${s} --outdir /workspace/cx/agy_exp/runs \
    --cell rglru-H192-k4 --layers 3 --hid 192 --s_hid 48 --inst_hid 128 \
    --um_var 3 --odrop 0.06 --ema 0.995 --epochs 12 --wd 0.02 \
    --mirror exact --pmirror 0.5 --mirreg 1,2,3 --evals 4 --seed ${s} \
    > /workspace/cx/agy_exp/logs/WLOB2R_s${s}.log 2>&1 &
  PIDS+=($!)
  echo "Launched WLOB2R_s${s} pid=$!"
  [ "$s" != "300" ] && sleep 35
done
FAIL=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || FAIL=1
done
echo "ALL WLOB2R JOBS FINISHED (FAIL=$FAIL)"
/venv/main/bin/python3 -u /workspace/cx/agy_exp/eval_wlob.py \
  QE3M12_s96,QE3M12_s197,QE3M12_s300 \
  WLOB2R_s96,WLOB2R_s197,WLOB2R_s300 | tee /workspace/cx/agy_exp/logs/eval_wlob2r_vs_qe3m12.log
/venv/main/bin/python3 -u /workspace/cx/agy_exp/eval_wlob.py \
  QDF_s96,QDF_s197,QDF_s300 \
  WLOB2R_s96,WLOB2R_s197,WLOB2R_s300 | tee /workspace/cx/agy_exp/logs/eval_wlob2r_vs_qdf.log
