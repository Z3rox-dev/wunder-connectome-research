#!/bin/bash
set -e
cd /workspace/cx
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NT=4
export CX_EVAL_BS=16
PY=/workspace/cx_lit_dae_nov09_env/bin/python
OUT=/dev/shm/agy_r2

rm -f ${OUT}/WAVE3_FSTEP_S2_DONE

echo "=== [0/2] WAITING FOR STB_END, WAVE3_PW3_S2_DONE & XFIT TEACHERS ($(date -u +%H:%M:%SZ)) ==="
until grep -q "STB_END" /workspace/cx/logs/stb.status 2>/dev/null && [ -f ${OUT}/WAVE3_PW3_S2_DONE ] && [ -s ${OUT}/valid_tchSUPAF.npy ] && [ -s ${OUT}/valid_tchSUPBF.npy ]; do
  sleep 20
done
while pgrep -f "train.py --name|eval_inp3.py" >/dev/null; do
  sleep 15
done
sleep 5

ln -sfn ${OUT}/train_tchSUPA.npy ${OUT}/train_tchSUPAF.npy
ln -sfn ${OUT}/train_tchSUPB.npy ${OUT}/train_tchSUPBF.npy

echo "=== [1/2] RUNNING 3.0-EPOCH CLEAN F-STEPS -> PW3AF_s{96,197} + PW3BF_s300 ($(date -u +%H:%M:%SZ)) ==="
run_f() {
  local outn=$1
  local initn=$2
  local tch=$3
  local sd=$4
  $PY -u /workspace/cx/agy_exp/train_wlob3.py \
    --name ${outn} --outdir ${OUT} \
    --cell rglru-H192-k4-c1536 --layers 3 --hid 192 --s_hid 48 --inst_hid 128 \
    --um_var 3 --hzt 5,20 --hzg 0.25 --hzm 0.5 --tdb 1.0 \
    --odrop 0.03 --ema 0.98 --epochs 3.0 --lr 2e-4 --wd 0.01 \
    --validonly all --vrep 1 \
    --teacher ${OUT}/train_tch${tch}.npy --kd 30 --kdreg 1.0,0.75,0.75,2.0 \
    --init ${OUT}/${initn}.pt --evals 1 --save_all_evals 0 --seed ${sd} \
    > ${OUT}/${outn}.log 2>&1 || \
  $PY -u /workspace/cx/agy_exp/train_wlob3.py \
    --name ${outn} --outdir ${OUT} \
    --cell rglru-H192-k4-c1536 --layers 3 --hid 192 --s_hid 48 --inst_hid 128 \
    --um_var 3 --hzt 5,20 --hzg 0.25 --hzm 0.5 --tdb 1.0 \
    --odrop 0.03 --ema 0.98 --epochs 3.0 --lr 2e-4 --wd 0.01 \
    --validonly all --vrep 1 \
    --teacher ${OUT}/train_tch${tch}.npy --kd 30 --kdreg 1.0,0.75,0.75,2.0 \
    --init ${OUT}/${initn}.pt --evals 1 --save_all_evals 0 --seed ${sd} \
    > ${OUT}/${outn}.log 2>&1
}

PIDS=()
run_f PW3AF_s96 PW3A_s96 SUPAF 96 &
PIDS+=($!)
sleep 20

run_f PW3AF_s197 PW3A_s197 SUPAF 197 &
PIDS+=($!)
sleep 20

run_f PW3BF_s300 PW3B_s300 SUPBF 300 &
PIDS+=($!)

FAIL=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || FAIL=1
done

for nm in PW3AF_s96 PW3AF_s197 PW3BF_s300; do
  [ -s ${OUT}/${nm}.pt ] || FAIL=1
done

if [ "$FAIL" -ne 0 ]; then
  echo "WAVE3 FSTEP FAILED ON S2 at $(date -u +%H:%M:%SZ)"
  exit 1
fi

echo "=== [2/2] CLEANING TEMPORARY SUP TEACHERS ON S2 ($(date -u +%H:%M:%SZ)) ==="
# Wait until main has finished copying train_tchSUPA.npy (or keep until WAVE3_FSTEP_S2_DONE)
ls -lh ${OUT}/PW3AF_s*.pt ${OUT}/PW3BF_s*.pt
touch ${OUT}/WAVE3_FSTEP_S2_DONE
echo "ALL WAVE3 PW3 F-STEPS FINISHED ON S2 at $(date -u +%H:%M:%SZ)"
