#!/bin/bash
# production packages on the 400 held-out train pieces (their nets never saw those pieces: fit = p[400:])
cd /workspace/cx; PY=/venv/main/bin/python
run() { n=$1; d=$2; [ -d $d ] && [ ! -s /dev/shm/pred_hold/$n.npy ] && $PY fx_run_pkg_hold.py $d $n 14 > logs/fx_hold_$n.log 2>&1; }
( run RT105 /workspace/out/RT105_wlob5_r3pair_r0gate_ro_int8; run RT102 /workspace/out/agy_RT102_r3pair; run RT103 /workspace/out/RT103_wlob5_r3pair_r0gate_int8; run RT106 /workspace/out/RT106; run RT99 /workspace/out/RT99_ct_vnni; run RT104 /workspace/out/RT104_ct3_wlob5_r3pair_int8 ) &
( run RT107 /workspace/out/RT107; run RT105s /workspace/out/RT105s_wlob5_fast_r0gate_ro_int8; run RT102sk /workspace/out/RT102sk_wlob5_fast_fixk_int8; run RT108 /workspace/out/RT108; run RT101 /workspace/out/RT101_ct2_wlob4_vnni_int8; run RT104s /workspace/out/RT104s_ct3_wlob5_fast_int8 ) &
( run RT110 /workspace/out/RT110; run RT103s /workspace/out/RT103s_wlob5_fast_r0gate_int8; run RT101s /workspace/out/RT101s_ct2_wlob4_fast_int8; run RT100r /workspace/out/RT100r_rebuild; run RT105q90 /workspace/out/RT105q90; run RT109 /workspace/out/RT109 ) &
wait
echo HOLD_PROD_DONE >> logs/fx_hold_prod.log
