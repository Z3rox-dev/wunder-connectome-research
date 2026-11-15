#!/bin/bash
# r1 (session Fable): PRODUCTION WorldLOB4 MEMBERS for a second-generation cell-conditional teacher (announced in PLAN.md 19:12 UTC).
# Recipe = agy's gatekeeper member (train_wlob4.py defaults: rglru-H192-k4-c1536-g40, um_var 3, hzt 4,16,64,256, 7 epochs, mirror exact on r1-r3) on production data:
#   WL4P_sS  = train(all) + valid(all) x3      WL4V1_sS = train(all) + V1 x3 (honest on V2)      WL4V2_sS = train(all) + V2 x3 (honest on V1)
# three slots, each P -> V1 -> V2 for one seed; slot B waits for PM3_DONE/FAIL, slot C for KR0_DONE.
cd /workspace/cx
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=4 CX_EVAL_BS=12 CX_FASTSCAN=1
PY=/venv/main/bin/python; OUTP=/workspace/cx/runs_p; ST=/workspace/cx/logs/fb_status.txt
run() { n=$1; shift; for try in 1 2 3; do grep -q "^DONE" logs/$n.log 2>/dev/null && return 0; "$@" > logs/$n.log 2>&1; grep -q "^DONE" logs/$n.log && return 0; echo "$n try $try failed $(date -u +%FT%TZ)" >> $ST; done; return 1; }
M="--cell rglru-H192-k4-c1536-g40 --um_var 3 --hzt 4,16,64,256 --epochs 7.0 --mirror exact --mirreg 1,2,3 --evals 1 --save_all_evals 0 --subset data/subset_all.npy --vrep 3 --outdir $OUTP"
slot() { s=$1
  run WL4P_s$s $PY -m agy_exp.train_wlob4 --name WL4P_s$s $M --addvalid all --seed $s
  run WL4V1_s$s $PY -m agy_exp.train_wlob4 --name WL4V1_s$s $M --addvalid v1 --seed $s
  run WL4V2_s$s $PY -m agy_exp.train_wlob4 --name WL4V2_s$s $M --addvalid v2 --seed $s
  echo "WL4M_SLOT_s${s}_END $(date -u +%FT%TZ)" >> $ST; }
echo "WL4M_START $(date -u +%FT%TZ)" >> $ST
slot 96 &
( until grep -q '^PM3_DONE\|^PM3_FAIL' $ST; do sleep 30; done; slot 197 ) &
( until grep -q '^KR0_DONE' $ST; do sleep 30; done; slot 300 ) &
wait
echo "WL4M_DONE $(date -u +%FT%TZ)" >> $ST
