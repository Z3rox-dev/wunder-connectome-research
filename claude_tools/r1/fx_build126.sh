#!/bin/bash
# Label-only partner (WLOB5ST_s300: RG-LRU WL5, labels only, train-only on fit, never saw hold) next to the distilled student.
#   honest twins (clean on hold):  HP0 = RT124s layout with honest nets;  HP1 = HP0 + partner 0.5 on r3 and r1;  HP3 = HP0 + partner 0.5 on r3 only
#   production:                    RT126 = RT124s + partner 0.5 on r3;     RT127 = RT124s + partner 0.5 on r3 and r1
cd /workspace/cx; PY=/venv/main/bin/python
QM="0.5,0,0,100;1,1,1,0;1,1,1,0;0,0,0,0"; L=${L:-audit_wl5/WLOB5ST_s300.pt}
[ -s runs_x/STW5T_s96_w12.pt ] || $PY patch_ro.py runs_h/STW5T_s96.pt runs_x/STW5T_s96_w12.pt W:1=0.0 W:2=0.0 > /dev/null
[ -s runs_x/STW5T_s96_w3a.pt ] || $PY patch_ro.py runs_h/STW5T_s96.pt runs_x/STW5T_s96_w3a.pt W:3=1.0 > /dev/null
AH="runs_h/STQU_s96.pt:0.65,0.65,0.65 runs_h/STQU_s197.pt:0.35,0.35,0.35"
AF="runs/MA15CT3F_s96.pt:0.65,0.65,0.65 runs/MA25CT3F_s197.pt:0.35,0.35,0.35"
b() { N=$1; shift; V=/workspace/out/${N}base; rm -rf $V /workspace/out/$N
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=6 $PY agy_exp/build_wlob5_sub.py $V /workspace/out/submission_${N}base.zip --base_zip /workspace/submission_RT91ab_teachAB_F2_int8.zip "$@" --mix_a 0.0,1.0,1.0 --mix_b 1.0 --qmix_a "$QM" 2>&1 | grep -v Warning | tail -n 1
  $PY mkrow2.py $V /workspace/out/$N x x x x x x x x x 0.0 | tail -n 1; rm -rf /workspace/out/$N/__pycache__ /workspace/out/submission_${N}base.zip; }
b HP0 --A_mg $AH --WA runs_x/STW5T_s96_w12.pt:1.0,1.0,1.0 --WB runs_x/STW5T_s96_w3a.pt:1.0
b HP1 --A_mg $AH --WA runs_x/STW5T_s96_w12.pt:1.0,0.5,1.0 $L:0.0,0.5,0.0 --WB runs_x/STW5T_s96_w3a.pt:0.5 $L:0.5
b HP3 --A_mg $AH --WA runs_x/STW5T_s96_w12.pt:1.0,1.0,1.0 --WB runs_x/STW5T_s96_w3a.pt:0.5 $L:0.5
b RT126 --A_mg $AF --WA runs_x/PW5CT3_s197_w12.pt:1.0,1.0,1.0 --WB runs_x/PW5CT3_s197_w3a.pt:0.5 $L:0.5
b RT127 --A_mg $AF --WA runs_x/PW5CT3_s197_w12.pt:1.0,0.5,1.0 $L:0.0,0.5,0.0 --WB runs_x/PW5CT3_s197_w3a.pt:0.5 $L:0.5
echo BUILT_ALL
for n in HP0 HP1 HP3; do ( $PY fx_run_pkg_hold.py /workspace/out/$n $n 9 > logs/fx_hold_$n.log 2>&1 ) & done; wait
$PY fx_hj.py HP0 HP3 HP1 > logs/fx_build126_hj.log 2>&1
for n in RT126 RT127; do ( $PY fx_run_pkg_hold.py /workspace/out/$n $n 12 > logs/fx_hold_$n.log 2>&1 ) & done; wait
$PY fx_hj.py RT124s RT126 RT127 > logs/fx_build126_hjp.log 2>&1
echo BUILD126_DONE
