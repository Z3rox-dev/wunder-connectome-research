#!/usr/bin/env bash
set -euo pipefail

echo "[$(date -u +%FT%TZ)] Resumed Wave-1 waiter: monitoring main PIDs (1673010 1673011 1673012) and s2 WAVE1_S2_DONE..."

while kill -0 1673010 2>/dev/null || kill -0 1673011 2>/dev/null || kill -0 1673012 2>/dev/null; do
    sleep 15
done
echo "[$(date -u +%FT%TZ)] Main Arm A (WLOB3ST s300,s400,s500) finished! Waiting for s2 Arm B (WLOB3HZST)..."

while true; do
    if ssh -p 35988 root@3.87.100.167 'test -f /dev/shm/agy_r2/WAVE1_S2_DONE'; then
        break
    fi
    sleep 15
done

echo "[$(date -u +%FT%TZ)] Syncing s2 WLOB3HZST checkpoints & cached WLOB2ST preds for out-of-period evaluation..."
scp -P 35988 -q 'root@3.87.100.167:/dev/shm/agy_r2/WLOB3HZST_s*.pt' /workspace/cx/agy_exp/runs/
scp -P 35988 -q 'root@3.87.100.167:/dev/shm/agy_r2/WLOB3HZST_s*.log' /workspace/cx/agy_exp/logs/
scp -P 35988 -q root@3.87.100.167:/dev/shm/agy_r2/agy_wl2st_ens.npy /tmp/agy_wl2st_ens.npy || true

echo "[$(date -u +%FT%TZ)] Running complete out-of-period Wave-1 evaluation on all 1,873 valid sequences..."
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=4 CX_FASTSCAN=1 \
    /venv/main/bin/python3 -u /workspace/cx/agy_exp/eval_wave1_v3.py \
    | tee /workspace/cx/agy_exp/logs/wave1_v3_eval.log

if [ -f /tmp/agy_wlob3_all6_2v.npy ]; then
    scp -P 35988 -q /tmp/agy_wlob3_all6_2v.npy root@3.87.100.167:/dev/shm/agy_r2/agy_wlob3_all6_2v.npy || true
    rm -f /tmp/agy_wlob3_all6_2v.npy
fi
rm -f /tmp/agy_wl2st_ens.npy
echo "[$(date -u +%FT%TZ)] WAVE 1 COMPLETE!"
