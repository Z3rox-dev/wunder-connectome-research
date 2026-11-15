#!/bin/bash
# 11-12 (sessione Claude): WLOB2 solo-train con accumulatori "dall'ultimo cambio di quota" ANCHE senza decadimento (WLOB_STALE2=1), 3 semi, stessa ricetta di WLOB2ST.
cd /workspace/cx
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=4 CX_EVAL_BS=16 WLOB_STALE2=1
PY=/workspace/cx_lit_dae_nov09_env/bin/python
OUT=/dev/shm/cl_r; mkdir -p $OUT
run() {
  s=$1
  for try in 1 2 3; do
    [ -s $OUT/WL2U_s$s.pt ] && grep -q "^DONE" logs/WL2U_s$s.log 2>/dev/null && break
    $PY agy_exp/train_wlob2.py --name WL2U_s$s --outdir $OUT --addvalid '' --mirror exact --pmirror 0.5 --mirreg 1,2,3 --seed $s --evals 2 --epochs 12 > logs/WL2U_s$s.log 2>&1
    grep -q "^DONE" logs/WL2U_s$s.log && break
    echo "WL2U_s$s try $try failed $(date -u +%FT%TZ)" >> logs/night_s2.status
  done
}
echo "WL2U_START $(date -u +%FT%TZ)" >> logs/night_s2.status
run 300 & sleep 30; run 400 & sleep 30; run 500 &
wait
if grep -q "^DONE" logs/WL2U_s300.log && grep -q "^DONE" logs/WL2U_s400.log && grep -q "^DONE" logs/WL2U_s500.log; then echo "WL2U_DONE $(date -u +%FT%TZ)" >> logs/night_s2.status; else echo "WL2U_FAIL $(date -u +%FT%TZ)" >> logs/night_s2.status; fi
