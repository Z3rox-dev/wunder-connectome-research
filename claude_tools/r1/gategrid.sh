#!/bin/bash
# honest twins of the RT123s layout (STQU pair on r0 + ONE STW5T_s96 everywhere) with different r0 gate rules; clean hold + V2
cd /workspace/cx; PY=/venv/main/bin/python
[ -s runs_x/STW5T_s96_w2.pt ] || $PY patch_ro.py runs_h/STW5T_s96.pt runs_x/STW5T_s96_w2.pt W:2=0.0 > /dev/null
A="runs_h/STQU_s96.pt:0.65,0.65,0.65 runs_h/STQU_s197.pt:0.35,0.35,0.35"
b() { N=$1; QM=$2; V=/workspace/out/${N}base; rm -rf $V
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=6 $PY agy_exp/build_wlob5_sub.py $V /workspace/out/submission_${N}base.zip --base_zip /workspace/submission_RT91ab_teachAB_F2_int8.zip --A_mg $A --WA runs_x/STW5T_s96_w2.pt:1.0,1.0,1.0 --WB runs_h/STW5T_s96.pt:1.0 --mix_a 0.0,1.0,1.0 --mix_b 1.0 --qmix_a "$QM" 2>&1 | grep -v Warning | tail -n 1
  $PY mkrow2.py $V /workspace/out/$N x x x x x x x x x 0.0 > /dev/null; rm -rf /workspace/out/$N/__pycache__ /workspace/out/submission_${N}base.zip; }
b HG1 "0.5,0,0,100;1,1,1,0;1,1,1,0;0,0,0,0"
b HG2 "0.7,0,0,100;1,1,1,0;1,1,1,0;0,0,0,0"
b HG3 "0.5,0.25,0,100;1,1,1,0;1,1,1,0;0,0,0,0"
b HG4 "0.5,0.5,0.5,0;1,1,1,0;1,1,1,0;0,0,0,0"
b HG5 "0.7,0.35,0,100;1,1,1,0;1,1,1,0;0,0,0,0"
b HG6 "1,1,1,0;1,1,1,0;1,1,1,0;0,0,0,0"
b HG7 "0.3,0,0,100;1,1,1,0;1,1,1,0;0,0,0,0"
for n in HG1 HG2 HG3 HG4; do ( $PY fx_run_pkg_hold.py /workspace/out/$n $n 9 > logs/fx_hold_$n.log 2>&1 ) & done; wait
for n in HG5 HG6 HG7; do ( $PY fx_run_pkg_hold.py /workspace/out/$n $n 12 > logs/fx_hold_$n.log 2>&1 ) & done; wait
for n in HG1 HG2 HG3 HG4 HG5 HG6 HG7; do $PY run_pkg_v2.py /workspace/out/$n ${n}_k v2 30 > logs/fx_v2_$n.log 2>&1; done
$PY fx_hj.py HG1 HG2 HG3 HG4 HG5 HG6 HG7 > logs/fx_gategrid.log 2>&1
$PY cells.py 0 HG1_k HG2_k HG3_k HG4_k HG5_k HG6_k HG7_k >> logs/fx_gategrid.log 2>&1
$PY fx_hamp.py HG1 >> logs/fx_gategrid.log 2>&1
echo GATEGRID_DONE >> logs/fx_gategrid.log
