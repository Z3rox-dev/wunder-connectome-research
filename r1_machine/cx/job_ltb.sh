#!/bin/bash
# 2026-11-08: second B-side lineage LTB = 6 LE8B + 4 new production TCN (LE8TCNB s700-1000, LE8TCNA recipe), teacher on disk (data/), then B students (RT70a B recipe, F-step LTAO).
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1 CX_NOPIN=1
fail() { echo LTB_FAIL_$1 >> logs/queue_e8b.out; exit 1; }
K="--addvalid all --vrep 3 --cell tcn --hid 256 --layers 11 --bs 16 --chunk 1000 --epochs 8 --maskw data/train_pm.npy --teacher data/train_tch10.npy --kd 0 --unmix 1 --sside 48 --lr 0.001 --kdreg 0.5,0.5,0.5,2 --hier 128 --dist 1.0 --compile 1 --evals 1 --nseq 0 --graph 1"
for wave in "700 800" "900 1000"; do
  for s in $wave; do python train.py --name LE8TCNB_s$s $K --seed $s > logs/LE8TCNB_s$s.log 2>&1 & sleep 60; done; wait
done
for s in 700 800 900 1000; do grep -q 'DONE best' logs/LE8TCNB_s$s.log || fail tcn$s; done
echo LTB_TCN_DONE >> logs/queue_e8b.out
python teacher.py LTB LE8B_s700 LE8B_s800 LE8B_s900 LE8B_s1000 LE8B_s1100 LE8B_s1200 LE8TCNB_s700 LE8TCNB_s800 LE8TCNB_s900 LE8TCNB_s1000 > logs/teacher_LTB.log 2>&1 || fail teacher
C="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --maskfloor 0.1 --kd 30 --dist 1.0 --unmix 1 --sside 48 --hier 128 --kdreg 0.5,0.5,0.5,2 --compile 1 --fast 1 --graph 1"
M="$C --epochs 14 --lr 0.001 --addvalid all --vrep 3 --subset data/subset_all.npy --evals 2"
FB="$C --sx 256,2048 --epochs 3 --lr 0.0002 --teacher /dev/shm/train_tchLTAO.npy --validonly all --vrep 1 --evals 1 --seed 7"
export CX_NOPIN=1
python train.py --name QCTK15E_s96 $M --teacher data/train_tchLTB.npy --sx 256,2048 --tick 3 --nb 15 --seed 96 > logs/QCTK15E_s96.log 2>&1 & sleep 30
python train.py --name QCTK25_s197 $M --teacher data/train_tchLTB.npy --sx 256,2048 --tick 1 --nb 25 --seed 197 > logs/QCTK25_s197.log 2>&1 & wait
for n in QCTK15E_s96 QCTK25_s197; do [ -f runs/${n}_last.pt ] || fail $n; done
python train.py --name QCRF2TK15E_s96 $FB --tick 3 --nb 15 --init runs/QCTK15E_s96_last.pt > logs/QCRF2TK15E_s96.log 2>&1 &
python train.py --name QCRF2TK25_s197 $FB --tick 1 --nb 25 --init runs/QCTK25_s197_last.pt > logs/QCRF2TK25_s197.log 2>&1 & wait
for n in QCRF2TK15E_s96 QCRF2TK25_s197; do [ -f runs/$n.pt ] || fail $n; done
echo LTB_DONE >> logs/queue_e8b.out
