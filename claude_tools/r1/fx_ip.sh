#!/bin/bash
# IN-PERIOD judge for the teacher weight of the r3 specialists.  The production nets train on the valid sequences too, so for them a valid-period test piece is "in period" exactly like a hold piece of the train period.
# Honest analogue: specialist twins trained on fit_r3 + V1_r3 (valid teacher = clean HF), judged on V2 (in-period valid) and on hold.  kd 30 against kd 15 (and 7.5), RG then GLA.  Two lanes.
cd /workspace/cx; PY=/venv/main/bin/python
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=4 CX_EVAL_BS=12 CX_NOPIN=1 CX_FASTSCAN=1
LOG=logs/fx_spec.log; st() { echo "$1 $(date -u +%FT%TZ)" >> $LOG; }
W="--layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 --kdreg 1.0,0.75,0.75,2.0 --save_all_evals 0"
RG80=rglru-H192-k4-c1536-g80; GLA=gla-H6-k8-d32-c1536-g60; TS=/workspace/tch_oof/sph/train_tchSPH.npy
ip() { n=$1; init=$2; cell=$3; seed=$4; kd=$5
  CX_VREG=3 $PY -u agy_exp/train_wlob5_vr.py --name $n --outdir /workspace/cx/runs_x --cell $cell $W --mirror "" --kd $kd --odrop 0.03 --ema 0.98 --epochs 4.0 --lr 0.0004 --wd 0.01 --addvalid v1 --vrep 1 --subset data/fit_r3.npy --teacher $TS --init $init --seed $seed --evals 1 > logs/$n.log 2>&1
  if grep -q "^DONE" logs/$n.log && [ -s runs_x/$n.pt ]; then $PY fx_infer_hold.py $n=runs_x/$n.pt >> $LOG 2>&1; $PY infer_w5.py $n runs_x/$n.pt amp >> $LOG 2>&1; st "SPEC_OK $n"; else st "SPEC_FAIL $n"; fi; }
st IP_START
( ip IPC6_kd30 runs_x/STW5C6N_s96.pt $RG80 96 30; ip IPG4_kd30 audit_wl5/STW5GCT4N_s197.pt $GLA 197 30; ip IPC6_kd7 runs_x/STW5C6N_s96.pt $RG80 96 7.5 ) &
sleep 40
( ip IPC6_kd15 runs_x/STW5C6N_s96.pt $RG80 96 15; ip IPG4_kd15 audit_wl5/STW5GCT4N_s197.pt $GLA 197 15 ) &
wait
st IP_DONE
