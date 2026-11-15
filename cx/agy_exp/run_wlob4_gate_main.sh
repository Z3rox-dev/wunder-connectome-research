#!/bin/bash
set -e
cd /workspace/cx
mkdir -p /workspace/cx/agy_exp/logs /workspace/cx/agy_exp/runs

echo "[$(date -u +%FT%TZ)] WLOB4_GATE_QUEUED on main (waiting politely for ct_infer.py to finish)" | tee -a /workspace/cx/agy_exp/logs/wlob4_gate.status
while pgrep -f "ct_infer.py" > /dev/null 2>&1; do
    sleep 25
done
sleep 5

echo "[$(date -u +%FT%TZ)] WLOB4_GATE_START on main: 3x WLOB4ST_s{300,400,500} (solo-train, 7ep, hzt=4,16,64,256, um_var=3, g40)" | tee -a /workspace/cx/agy_exp/logs/wlob4_gate.status

for S in 300 400 500; do
    CX_EVAL_BS=12 /venv/main/bin/python -m agy_exp.train_wlob4 \
        --name WLOB4ST_s${S} \
        --outdir /workspace/cx/agy_exp/runs \
        --cell rglru-H192-k4-c1536-g40 \
        --um_var 3 \
        --hzt 4,16,64,256 \
        --epochs 7.0 \
        --addvalid '' \
        --mirror exact \
        --mirreg 1,2,3 \
        --evals 2 \
        --save_all_evals 0 \
        --seed ${S} \
        > /workspace/cx/agy_exp/logs/WLOB4ST_s${S}.log 2>&1 &
done

wait
echo "[$(date -u +%FT%TZ)] WLOB4ST_TRAIN_DONE -> running eval_wlob4_gate.py" | tee -a /workspace/cx/agy_exp/logs/wlob4_gate.status

/venv/main/bin/python /workspace/cx/agy_exp/eval_wlob4_gate.py > /workspace/cx/agy_exp/logs/wlob4_gate_eval.log 2>&1

echo "[$(date -u +%FT%TZ)] WLOB4_GATE_DONE" | tee -a /workspace/cx/agy_exp/logs/wlob4_gate.status
