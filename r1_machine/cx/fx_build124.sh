#!/bin/bash
# RT124s = RT123s + readout from the clean hold grid: z-only on r1 (w15[1] = 0), 15-bin readout on r3 (w15[3] = 1.0);  RT124t: w15[3] = 0.8
cd /workspace/cx; PY=/venv/main/bin/python
$PY patch_ro.py runs_p/PW5CT3_s197.pt runs_x/PW5CT3_s197_w12.pt W:1=0.0 W:2=0.0
$PY patch_ro.py runs_p/PW5CT3_s197.pt runs_x/PW5CT3_s197_w3a.pt W:3=1.0
$PY patch_ro.py runs_p/PW5CT3_s197.pt runs_x/PW5CT3_s197_w3b.pt W:3=0.8
AF="runs/MA15CT3F_s96.pt:0.65,0.65,0.65 runs/MA25CT3F_s197.pt:0.35,0.35,0.35"; QM="0.5,0,0,100;1,1,1,0;1,1,1,0;0,0,0,0"
b() { N=$1; WA=$2; WB=$3; V=/workspace/out/${N}base; rm -rf $V
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=6 $PY agy_exp/build_wlob5_sub.py $V /workspace/out/submission_${N}base.zip --base_zip /workspace/submission_RT91ab_teachAB_F2_int8.zip --A_mg $AF --WA $WA --WB $WB --mix_a 0.0,1.0,1.0 --mix_b 1.0 --qmix_a "$QM" 2>&1 | grep -v Warning | tail -n 1
  $PY mkrow2.py $V /workspace/out/$N x x x x x x x x x 0.0; rm -rf /workspace/out/$N/__pycache__; }
b RT124s "runs_x/PW5CT3_s197_w12.pt:1.0,1.0,1.0" "runs_x/PW5CT3_s197_w3a.pt:1.0"
b RT124t "runs_x/PW5CT3_s197_w12.pt:1.0,1.0,1.0" "runs_x/PW5CT3_s197_w3b.pt:1.0"
for n in RT124s RT124t; do ( $PY fx_run_pkg_hold.py /workspace/out/$n $n 8 > logs/fx_hold_$n.log 2>&1 ) & done; wait
$PY fx_hj.py RT123s RT124s RT124t RT122s RT120 > logs/fx_hj_124.log 2>&1
echo BUILD124_DONE >> logs/fx_hj_124.log
