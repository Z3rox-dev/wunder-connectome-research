#!/bin/bash
# 2026-11-07: BIG TEACHER MEMBERS (Discord hint: top = generic ML, compute-bound). Train-only (pseudo-future), kd 0, seed 300; compare EVAL v1/v2 with LE8T_s300 (.6937/.6868).
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
while ! grep -qx -E 'E8BS_DONE|E8BS?_FAIL.*' logs/queue_e8b.out 2>/dev/null; do
  pgrep -f '^/bin/bash ./job_e8bs.sh' > /dev/null || break; sleep 60; done
B="--bs 16 --chunk 1000 --maskw data/train_pm.npy --teacher data/train_tch10.npy --kd 0 --unmix 1 --sside 48 --kdreg 0.5,0.5,0.5,2 --hier 128 --dist 1.0 --compile 1 --evals 4 --seed 300"
python train.py --name BIGA_s300 $B --cell mingru-H512 --hid 512 --layers 2 --lr 0.0005 --wd 0.05 --epochs 8 > logs/BIGA_s300.log 2>&1 & p1=$!; sleep 30
python train.py --name BIGB_s300 $B --cell mingru-H384 --hid 384 --layers 3 --lr 0.0005 --wd 0.05 --epochs 8 > logs/BIGB_s300.log 2>&1 & p2=$!; sleep 30
python train.py --name BIGC_s300 $B --cell mingru-H512 --hid 512 --layers 2 --lr 0.0005 --wd 0.05 --odrop 0.1 --epochs 12 > logs/BIGC_s300.log 2>&1 & p3=$!
wait $p1; wait $p2; wait $p3
for n in BIGA BIGB BIGC; do grep -q 'DONE best' logs/${n}_s300.log && echo BIG_${n}_OK >> logs/queue_e8b.out || echo BIG_FAIL_$n >> logs/queue_e8b.out; done
echo BIG_DONE >> logs/queue_e8b.out
