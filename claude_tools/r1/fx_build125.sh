#!/bin/bash
# RT125s = RT124s with the r0 minGRU pair taken BEFORE the F step (MA15CT3_s96 / MA25CT3_s197); production nets, so in-sample on hold: sign check only
cd /workspace/cx; PY=/venv/main/bin/python
AF="runs/MA15CT3_s96.pt:0.65,0.65,0.65 runs/MA25CT3_s197.pt:0.35,0.35,0.35"; QM="0.5,0,0,100;1,1,1,0;1,1,1,0;0,0,0,0"
rm -rf /workspace/out/RT125sbase /workspace/out/RT125s
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=6 $PY agy_exp/build_wlob5_sub.py /workspace/out/RT125sbase /workspace/out/submission_RT125sbase.zip --base_zip /workspace/submission_RT91ab_teachAB_F2_int8.zip --A_mg $AF --WA runs_x/PW5CT3_s197_w12.pt:1.0,1.0,1.0 --WB runs_x/PW5CT3_s197_w3a.pt:1.0 --mix_a 0.0,1.0,1.0 --mix_b 1.0 --qmix_a "$QM" 2>&1 | grep -v Warning | tail -n 2
$PY mkrow2.py /workspace/out/RT125sbase /workspace/out/RT125s x x x x x x x x x 0.0 | tail -n 1
rm -rf /workspace/out/RT125s/__pycache__ /workspace/out/submission_RT125sbase.zip
$PY fx_run_pkg_hold.py /workspace/out/RT125s RT125s 8 > logs/fx_hold_RT125s.log 2>&1
$PY fx_hj.py RT124s RT125s > logs/fx_build125_hj.log 2>&1
echo BUILD125_DONE
