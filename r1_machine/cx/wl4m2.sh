#!/bin/bash
# r1 (session Fable): WorldLOB4 production members, seeds 197 (gamma 6.0 = g60) and 300 (gamma 8.0 = g80) as asked by agy (PLAN 19:18Z); seed 96 (g40) runs in wl4m.sh.
cd /workspace/cx
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=4 CX_EVAL_BS=12 CX_FASTSCAN=1
PY=/venv/main/bin/python; OUTP=/workspace/cx/runs_p; ST=/workspace/cx/logs/fb_status.txt
run() { n=$1; shift; for try in 1 2 3; do grep -q "^DONE" logs/$n.log 2>/dev/null && return 0; "$@" > logs/$n.log 2>&1; grep -q "^DONE" logs/$n.log && return 0; echo "$n try $try failed $(date -u +%FT%TZ)" >> $ST; done; return 1; }
slot() { s=$1; g=$2
  M="--cell rglru-H192-k4-c1536-$g --um_var 3 --hzt 4,16,64,256 --epochs 7.0 --mirror exact --mirreg 1,2,3 --evals 1 --save_all_evals 0 --subset data/subset_all.npy --vrep 3 --outdir $OUTP"
  run WL4P_s$s $PY -m agy_exp.train_wlob4 --name WL4P_s$s $M --addvalid all --seed $s
  run WL4V1_s$s $PY -m agy_exp.train_wlob4 --name WL4V1_s$s $M --addvalid v1 --seed $s
  run WL4V2_s$s $PY -m agy_exp.train_wlob4 --name WL4V2_s$s $M --addvalid v2 --seed $s
  echo "WL4M_SLOT_s${s}_END $(date -u +%FT%TZ)" >> $ST; }
echo "WL4M2_START $(date -u +%FT%TZ)" >> $ST
( until grep -q '^PM3_DONE\|^PM3_FAIL' $ST; do sleep 30; done; slot 197 g60 ) &
( until grep -q '^KR0_DONE' $ST; do sleep 30; done; slot 300 g80 ) &
wait
echo "WL4M2_DONE $(date -u +%FT%TZ)" >> $ST
