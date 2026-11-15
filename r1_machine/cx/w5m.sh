#!/bin/bash
# r1 (session Fable), 11-13: PRODUCTION WorldLOB5 MEMBERS (label level, kd 0) for a third-generation teacher CT3 = CT2 + WorldLOB5 members.
# Recipe = agy's out-of-period gatekeeper WLOB5ST (run_wave5_main.sh: rglru-H192-k4-c1536, um_var 3, hzt 4,16,64,256, hzg 1.0, 7 epochs, mirror exact on r1-r3)
# on production data, like the WorldLOB4 members of CT2 (wl4m.sh / wl4m2.sh):
#   WL5P_sS  = train(all) + valid(all) x3      WL5V1_sS = train(all) + V1 x3 (honest on V2)      WL5V2_sS = train(all) + V2 x3 (honest on V1)
# seeds / gamma as for WorldLOB4: 96 g40, 197 g60, 300 g80.  Order inside a slot: V1, V2 first (they give the honest table), then P.
# slot A starts after CT2S_A_END, slot B after CT2S_B_END, slot C after CT2S_C_END  -> never more than 3 trainings on the GPU.
cd /workspace/cx
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=4 CX_EVAL_BS=12 CX_NOPIN=1 CX_FASTSCAN=1
PY=/venv/main/bin/python; OUTP=/workspace/cx/runs_p; ST=/workspace/cx/logs/fb_status.txt
run() { n=$1; shift; for try in 1 2 3; do grep -q "^DONE" logs/$n.log 2>/dev/null && [ -s $OUTP/$n.pt ] && return 0; "$@" > logs/$n.log 2>&1; grep -q "^DONE" logs/$n.log && [ -s $OUTP/$n.pt ] && return 0; echo "$n try $try failed $(date -u +%FT%TZ)" >> $ST; sleep 5; done; return 1; }
waitfor() { until grep -q "^$1" $ST 2>/dev/null; do sleep 20; done; }
slot() { s=$1; g=$2
  M="--cell rglru-H192-k4-c1536-$g --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --epochs 7.0 --kd 0 --mirror exact --pmirror 0.5 --mirreg 1,2,3 --evals 1 --save_all_evals 0 --subset data/subset_all.npy --vrep 3 --outdir $OUTP"
  run WL5V1_s$s $PY -u agy_exp/train_wlob5.py --name WL5V1_s$s $M --addvalid v1 --seed $s
  run WL5V2_s$s $PY -u agy_exp/train_wlob5.py --name WL5V2_s$s $M --addvalid v2 --seed $s
  run WL5P_s$s $PY -u agy_exp/train_wlob5.py --name WL5P_s$s $M --addvalid all --seed $s
  echo "WL5M_SLOT_s${s}_END $(date -u +%FT%TZ)" >> $ST; }
echo "WL5M_WAIT $(date -u +%FT%TZ)" >> $ST
( waitfor CT2S_A_END; echo "WL5M_A_START $(date -u +%FT%TZ)" >> $ST; slot 96 g40 ) &
( waitfor CT2S_B_END; sleep 45; echo "WL5M_B_START $(date -u +%FT%TZ)" >> $ST; slot 197 g60 ) &
( waitfor CT2S_C_END; sleep 20; echo "WL5M_C_START $(date -u +%FT%TZ)" >> $ST; slot 300 g80 ) &
wait
ok=1; for s in 96 197 300; do for v in V1 V2 P; do grep -q "^DONE" logs/WL5${v}_s$s.log 2>/dev/null && [ -s $OUTP/WL5${v}_s$s.pt ] || ok=0; done; done
[ $ok = 1 ] && echo "WL5M_DONE $(date -u +%FT%TZ)" >> $ST || echo "WL5M_FAIL $(date -u +%FT%TZ)" >> $ST
