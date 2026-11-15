#!/bin/bash
set -e
cd /workspace/cx
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NT=4
export CX_EVAL_BS=16
export CX_NOPIN=1
export CX_FASTSCAN=1

PY=/workspace/cx_lit_dae_nov09_env/bin/python
OUT=/dev/shm/agy_r2

rm -f ${OUT}/WAVE3_MG_S2_DONE

echo "=== [0/3] WAITING FOR WAVE3_FSTEP_S2_DONE ($(date -u +%H:%M:%SZ)) ==="
until [ -f ${OUT}/WAVE3_FSTEP_S2_DONE ]; do
  sleep 10
done
while pgrep -f "train_wlob3.py|train.py --name" >/dev/null; do
  sleep 10
done
sleep 3

C="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --maskfloor 0.1 --kd 30 --dist 1.0 --unmix 1 --sside 48 --hier 128 --kdreg 0.5,0.5,0.5,2 --compile 1 --fast 1 --graph 1"
M="$C --epochs 14 --lr 0.001 --addvalid all --vrep 3 --subset data/subset_all.npy --evals 2"
F="$C --epochs 3 --lr 0.0002 --validonly all --vrep 1 --evals 1 --seed 7"

stu() {
  local nm=$1; local qtd=$2; local tch=$3; local sd=$4; local ex=$5
  CX_QTD=${qtd} $PY train.py --name ${nm} $M --teacher ${OUT}/train_tch${tch}.npy ${ex} --seed ${sd} > ${OUT}/${nm}.log 2>&1 || \
  CX_QTD=${qtd} $PY train.py --name ${nm} $M --teacher ${OUT}/train_tch${tch}.npy ${ex} --seed ${sd} > ${OUT}/${nm}.log 2>&1
}

fstep() {
  local outn=$1; local qtd=$2; local tch=$3; local ex=$4; local initn=$5
  CX_QTD=${qtd} $PY train.py --name ${outn} $F --teacher ${OUT}/train_tch${tch}.npy ${ex} --init runs/${initn}_last.pt > ${OUT}/${outn}.log 2>&1 || \
  CX_QTD=${qtd} $PY train.py --name ${outn} $F --teacher ${OUT}/train_tch${tch}.npy ${ex} --init runs/${initn}_last.pt > ${OUT}/${outn}.log 2>&1
}

echo "=== [1/3] DISTILLING MA15W_s96 + MA25W_s197 + MBSX15W_s96 ON S2 ($(date -u +%H:%M:%SZ)) ==="
stu MA15W_s96 1 SUPA 96 "--tick 3 --nb 15" &
P1=$!
sleep 45
stu MA25W_s197 1 SUPA 197 "--tick 1 --nb 25" &
P2=$!
sleep 45
stu MBSX15W_s96 1 SUPB 96 "--sx 256,2048 --tick 3 --nb 15" &
P3=$!

wait $P1
wait $P2
wait $P3

for nm in MA15W_s96 MA25W_s197 MBSX15W_s96; do
  [ -s runs/${nm}_last.pt ] || { echo "Missing runs/${nm}_last.pt"; exit 1; }
done

echo "=== [2/3] CLEAN 3-EPOCH F-STEPS -> MA15WF_s96 + MA25WF_s197 + MBSX15WF_s96 ($(date -u +%H:%M:%SZ)) ==="
ln -sfn ${OUT}/train_tchSUPA.npy ${OUT}/train_tchSUPAF.npy
ln -sfn ${OUT}/train_tchSUPB.npy ${OUT}/train_tchSUPBF.npy

fstep MA15WF_s96 1 SUPAF "--tick 3 --nb 15" MA15W_s96 &
P1=$!
sleep 25
fstep MA25WF_s197 1 SUPAF "--tick 1 --nb 25" MA25W_s197 &
P2=$!
sleep 25
fstep MBSX15WF_s96 1 SUPBF "--sx 256,2048 --tick 3 --nb 15" MBSX15W_s96 &
P3=$!

wait $P1
wait $P2
wait $P3

for nm in MA15WF_s96 MA25WF_s197 MBSX15WF_s96; do
  [ -s runs/${nm}.pt ] || { echo "Missing runs/${nm}.pt"; exit 1; }
done

rm -f runs/MA15W_s96_last.pt runs/MA25W_s197_last.pt runs/MBSX15W_s96_last.pt runs/MA15WF_s96_last.pt runs/MA25WF_s197_last.pt runs/MBSX15WF_s96_last.pt
ls -lh runs/MA15WF_s96.pt runs/MA25WF_s197.pt runs/MBSX15WF_s96.pt
touch ${OUT}/WAVE3_MG_S2_DONE
echo "=== [3/3] ALL WAVE3 MINGRU S2 STUDENTS DONE ($(date -u +%H:%M:%SZ)) ==="
