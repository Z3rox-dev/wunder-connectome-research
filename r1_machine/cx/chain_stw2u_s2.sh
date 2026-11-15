#!/bin/bash
# 11-12 (sessione Claude): studenti WLOB2 in-periodo (train + V1x3, maestro TQU, ricetta STW2R) con e senza accumulatori non decaduti. Coppia appaiata, seme 96.
cd /workspace/cx
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=4 CX_EVAL_BS=16
PY=/workspace/cx_lit_dae_nov09_env/bin/python
OUT=/dev/shm/cl_r; mkdir -p $OUT
run() {
  n=$1; st=$2
  for try in 1 2 3; do
    grep -q "^DONE" logs/$n.log 2>/dev/null && break
    WLOB_STALE2=$st $PY agy_exp/train_wlob2.py --name $n --outdir $OUT --odrop 0.04 --epochs 9.5 --wd 0.015 --addvalid v1 --vrep 3 --teacher /dev/shm/train_tchTQU.npy --kd 30 --kdreg 1.0,0.75,0.75,2.0 --seed 96 --evals 4 > logs/$n.log 2>&1
    grep -q "^DONE" logs/$n.log && break
    echo "$n try $try failed $(date -u +%FT%TZ)" >> logs/night_s2.status
  done
}
echo "STW2U_START $(date -u +%FT%TZ)" >> logs/night_s2.status
run STW2U_s96 1 & sleep 40; run STW2C_s96 0 &
wait
if grep -q "^DONE" logs/STW2U_s96.log && grep -q "^DONE" logs/STW2C_s96.log; then echo "STW2U_DONE $(date -u +%FT%TZ)" >> logs/night_s2.status; else echo "STW2U_FAIL $(date -u +%FT%TZ)" >> logs/night_s2.status; fi
