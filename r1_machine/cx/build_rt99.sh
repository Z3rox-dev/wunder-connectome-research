#!/bin/bash
# r1 (session Fable): RT99 = RT98 layout with the CT students of Claude-1 (r0: MA15CTF_s96 .65 + MA25CTF_s197 .35; r1/r2: PW3CTF_s96 .55 + PW2CTF_s197 .45; r3: PW3CTF_s197 .55 + PW2CTF_s300 .45), exact router, then Claude-1's VNNI step.
# usage: build_rt99.sh NAME "A_mg args" "WA args" "WB args"
cd /workspace/cx
NAME=$1; AMG=$2; WA=$3; WB=$4
B=/tmp/b_$NAME; A=/tmp/${NAME}_a; V=/workspace/out/$NAME
rm -rf $B $A $V; mkdir -p /workspace/out
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 /venv/main/bin/python agy_exp/build_wlob3_sub.py $B /workspace/out/${NAME}_avx2only.zip --base_zip /workspace/submission_RT91ab_teachAB_F2_int8.zip --A_mg $AMG --WA $WA --WB $WB --mix_a 0.0,1.0,1.0 --mix_b 1.0 2>&1 | grep -v Warning | tail -3
mkdir -p $A && (cd $A && unzip -q /workspace/out/${NAME}_avx2only.zip)
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 /venv/main/bin/python runs_p/build_vnni_fb.py $A $V 2>&1 | tail -4
rm -rf $V/__pycache__; (cd $V && zip -q -r ../submission_${NAME}_int8.zip . -x "__pycache__/*")
ls -la /workspace/out/submission_${NAME}_int8.zip $V
echo BUILD_DONE
