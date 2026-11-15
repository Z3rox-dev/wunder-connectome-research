#!/bin/bash
# 2026-11-07: A students of the new lineage E8B (exact RT70a A recipe; same F-step teacher E8AO as RT70a/RT81).
cd /workspace/cx; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1
while ! grep -qx -E 'E8B_DONE|E8B_FAIL.*' logs/queue_e8b.out 2>/dev/null; do
  pgrep -f '^/bin/bash ./job_e8b.sh' > /dev/null || { grep -qx E8B_DONE logs/queue_e8b.out 2>/dev/null || { echo E8BS_FAIL_upstream_died >> logs/queue_e8b.out; exit 1; }; }
  sleep 60; done
grep -qx E8B_DONE logs/queue_e8b.out || { echo E8BS_FAIL_upstream >> logs/queue_e8b.out; exit 1; }
C="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --maskfloor 0.1 --kd 30 --dist 1.0 --unmix 1 --sside 48 --hier 128 --kdreg 0.5,0.5,0.5,2 --compile 1 --fast 1 --graph 1"
M="$C --epochs 14 --lr 0.001 --addvalid all --vrep 3 --subset data/subset_all.npy --evals 2"
FA="$C --epochs 3 --lr 0.0002 --teacher /dev/shm/train_tchE8AO.npy --validonly all --vrep 1 --evals 1 --seed 7"
/venv/main/bin/python train.py --name PBTK15E_s96 $M --teacher /dev/shm/train_tchE8B.npy --tick 3 --nb 15 --seed 96 > logs/PBTK15E_s96.log 2>&1 &
p1=$!; sleep 30
/venv/main/bin/python train.py --name PBTK25_s197 $M --teacher /dev/shm/train_tchE8B.npy --tick 1 --nb 25 --seed 197 > logs/PBTK25_s197.log 2>&1 &
p2=$!; wait $p1; wait $p2
for n in PBTK15E_s96 PBTK25_s197; do [ -f runs/${n}_last.pt ] || { echo E8BS_FAIL_$n >> logs/queue_e8b.out; exit 1; }; done
/venv/main/bin/python train.py --name PBRF2TK15E_s96 $FA --tick 3 --nb 15 --init runs/PBTK15E_s96_last.pt > logs/PBRF2TK15E_s96.log 2>&1 &
p1=$!
/venv/main/bin/python train.py --name PBRF2TK25_s197 $FA --tick 1 --nb 25 --init runs/PBTK25_s197_last.pt > logs/PBRF2TK25_s197.log 2>&1 &
p2=$!; wait $p1; wait $p2
for n in PBRF2TK15E_s96 PBRF2TK25_s197; do [ -f runs/$n.pt ] || { echo E8BS_FAIL_$n >> logs/queue_e8b.out; exit 1; }; done
echo E8BS_DONE >> logs/queue_e8b.out
