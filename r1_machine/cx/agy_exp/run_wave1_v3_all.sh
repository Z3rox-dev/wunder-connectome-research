#!/usr/bin/env bash
set -euo pipefail

mkdir -p /workspace/cx/agy_exp/logs /workspace/cx/agy_exp/runs

echo "[$(date -u +%FT%TZ)] Launching Wave-1 Arm B (WLOB3HZST s300,s400,s500) on s2..."
ssh -p 35988 root@3.87.100.167 'cat > /dev/shm/agy_r2/run_w1_s2.sh << '\''EOF'\''
#!/usr/bin/env bash
set -euo pipefail
rm -f /dev/shm/agy_r2/WAVE1_S2_DONE
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=4 CX_EVAL_BS=16
PY=/workspace/cx_lit_dae_nov09_env/bin/python
cd /workspace/cx
for s in 300 400 500; do
    $PY -u /workspace/cx/agy_exp/train_wlob3.py \
        --name WLOB3HZST_s${s} \
        --outdir /dev/shm/agy_r2 \
        --hzt 5,20 --hzg 0.25 --hzm 0.5 --tdb 1.0 \
        --um_var 1 --odrop 0.06 --ema 0.995 \
        --epochs 8.0 --bs 16 --chunk 1000 --lr 1e-3 --wd 2e-2 \
        --addvalid "" --mirror exact --pmirror 0.5 --mirreg 1,2,3 \
        --evals 4 --save_all_evals 1 --seed ${s} \
        > /dev/shm/agy_r2/WLOB3HZST_s${s}.log 2>&1 &
done
wait
touch /dev/shm/agy_r2/WAVE1_S2_DONE
EOF
chmod +x /dev/shm/agy_r2/run_w1_s2.sh
nohup /dev/shm/agy_r2/run_w1_s2.sh > /dev/shm/agy_r2/run_w1_s2.master.log 2>&1 < /dev/null &
sleep 1
ps aux | grep train_wlob3 | grep -v grep | wc -l'

echo "[$(date -u +%FT%TZ)] Launching Wave-1 Arm A (WLOB3ST s300,s400,s500) on main..."
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=4 CX_EVAL_BS=16
PY=/venv/main/bin/python3
cd /workspace/cx
for s in 300 400 500; do
    $PY -u /workspace/cx/agy_exp/train_wlob3.py \
        --name WLOB3ST_s${s} \
        --outdir /workspace/cx/agy_exp/runs \
        --hz 0 --um_var 1 --odrop 0.06 --ema 0.995 \
        --epochs 8.0 --bs 16 --chunk 1000 --lr 1e-3 --wd 2e-2 \
        --addvalid "" --mirror exact --pmirror 0.5 --mirreg 1,2,3 \
        --evals 4 --save_all_evals 1 --seed ${s} \
        > /workspace/cx/agy_exp/logs/WLOB3ST_s${s}.log 2>&1 &
done
wait
echo "[$(date -u +%FT%TZ)] Main Arm A (WLOB3ST) finished! Waiting for s2 Arm B (WLOB3HZST)..."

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
