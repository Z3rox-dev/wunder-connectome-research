#!/bin/bash
# r1 (session Fable): build a WorldLOB5 (or mixed v4/v5) package with agy's builder, CPU only.
# usage: build_w5.sh NAME "A_mg specs" "WA specs" "WB specs" [mix_a] [mix_b]
cd /workspace/cx
NAME=$1; AMG=$2; WA=$3; WB=$4; MIXA=${5:-0.0,1.0,1.0}; MIXB=${6:-1.0}
V=/workspace/out/$NAME; rm -rf $V; mkdir -p /workspace/out
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 /venv/main/bin/python agy_exp/build_wlob5_sub.py $V /workspace/out/submission_${NAME}.zip --base_zip /workspace/submission_RT91ab_teachAB_F2_int8.zip --A_mg $AMG --WA $WA --WB $WB --mix_a $MIXA --mix_b $MIXB 2>&1 | grep -v Warning | tail -n 8
ls -la /workspace/out/submission_${NAME}.zip $V 2>&1 | cut -c1-120
echo BUILD_DONE
