#!/bin/bash
# RT121 family (r1): ONE unmirrored CT3 WorldLOB5 student for r1, r2, r3 and as the gated partner on r0.
#   RT121  : post-F nets, r3 pair with WL4 (as RT120)      RT121s : post-F, single WL5 on r3 (fast)
#   RT122s : PRE-F nets everywhere (WL5 PW5CT3_s197, minGRU *_last before F), single WL5 on r3
#   RT123s : pre-F WL5, post-F minGRU pair on r0
cd /workspace/cx; PY=/venv/main/bin/python
md5sum agy_exp/wlob5_c.c | grep -q "^167187d3f1d1288bb8477e839b570d5b" || { echo "kernel is not the patched one"; exit 1; }
grep -q "3e-2" agy_exp/build_wlob5_sub.py || { echo "builder without the fallback tolerance"; exit 1; }
$PY patch_ro.py runs_p/PW5CT3F_s197.pt runs_x/PW5CT3F_s197_w2.pt W:2=0.0
$PY patch_ro.py runs_p/PW5CT3_s197.pt runs_x/PW5CT3_s197_w2.pt W:2=0.0
AF="runs/MA15CT3F_s96.pt:0.65,0.65,0.65 runs/MA25CT3F_s197.pt:0.35,0.35,0.35"
AP="runs/MA15CT3_s96_last.pt:0.65,0.65,0.65 runs/MA25CT3_s197_last.pt:0.35,0.35,0.35"
QM="0.5,0,0,100;1,1,1,0;1,1,1,0;0,0,0,0"
b() { N=$1; AMG=$2; WA=$3; WB=$4; V=/workspace/out/${N}base; rm -rf $V
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 $PY agy_exp/build_wlob5_sub.py $V /workspace/out/submission_${N}base.zip --base_zip /workspace/submission_RT91ab_teachAB_F2_int8.zip --A_mg $AMG --WA $WA --WB $WB --mix_a 0.0,1.0,1.0 --mix_b 1.0 --qmix_a "$QM" 2>&1 | grep -v Warning | tail -n 3
  $PY mkrow2.py $V /workspace/out/$N x x x x x x x x x 0.0; rm -rf /workspace/out/$N/__pycache__; }
b RT121  "$AF" "runs_x/PW5CT3F_s197_w2.pt:1.0,1.0,1.0" "runs_p/PW5CT3F_s197.pt:0.55 runs_p/PW4CT2F_s197.pt:0.45"
b RT121s "$AF" "runs_x/PW5CT3F_s197_w2.pt:1.0,1.0,1.0" "runs_p/PW5CT3F_s197.pt:1.0"
b RT122s "$AP" "runs_x/PW5CT3_s197_w2.pt:1.0,1.0,1.0"  "runs_p/PW5CT3_s197.pt:1.0"
b RT123s "$AF" "runs_x/PW5CT3_s197_w2.pt:1.0,1.0,1.0"  "runs_p/PW5CT3_s197.pt:1.0"
for n in RT121 RT121s; do ( $PY fx_run_pkg_hold.py /workspace/out/$n $n 14 > logs/fx_hold_$n.log 2>&1 ) & done; wait
for n in RT122s RT123s; do ( $PY fx_run_pkg_hold.py /workspace/out/$n $n 14 > logs/fx_hold_$n.log 2>&1 ) & done; wait
$PY fx_hj.py RT120 RT121 RT121s RT122s RT123s RT120sz RT104 RT105 > logs/fx_hj_121.log 2>&1
echo BUILD121_DONE >> logs/fx_hj_121.log
