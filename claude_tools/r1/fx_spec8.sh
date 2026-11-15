#!/bin/bash
# r3 strong specialist twins: more points on the teacher-weight axis (kd 15 gave hold +6.6 / V2 -16.6, kd 60 hold -5.5 / V2 +13.0 against kd 30): kd 7.5 and kd 0 for the RG, kd 15 for the GLA.
# Three fixed lanes, started after fx_spec7 has finished.
cd /workspace/cx; PY=/venv/main/bin/python
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=4 CX_EVAL_BS=12 CX_NOPIN=1 CX_FASTSCAN=1
LOG=logs/fx_spec.log; st() { echo "$1 $(date -u +%FT%TZ)" >> $LOG; }
for i in $(seq 1 720); do grep -q "SPEC7_DONE" $LOG && break; sleep 20; done
T6=/workspace/tch_oof/ct6/train_tchCT6.npy
ft() { n=$1; init=$2; cell=$3; seed=$4; kd=$5
  $PY -u agy_exp/train_wlob5.py --name $n --outdir /workspace/cx/runs_x --cell $cell --layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 --kd $kd --kdreg 1.0,0.75,0.75,2.0 --save_all_evals 0 --mirror "" --odrop 0.03 --ema 0.98 --epochs 4.0 --lr 0.0004 --wd 0.01 --addvalid "" --vrep 0 --subset data/fit_r3.npy --teacher $T6 --init $init --seed $seed --evals 1 > logs/$n.log 2>&1
  if grep -q "^DONE" logs/$n.log && [ -s runs_x/$n.pt ]; then $PY fx_infer_hold.py $n=runs_x/$n.pt >> $LOG 2>&1; $PY infer_w5.py $n runs_x/$n.pt amp >> $LOG 2>&1; st "SPEC_OK $n"; else st "SPEC_FAIL $n"; fi; }
st SPEC8_START
( ft SPVG_kd15 audit_wl5/STW5GCT4N_s197.pt gla-H6-k8-d32-c1536-g60 197 15 ) &
sleep 40
( ft SPV_kd7 runs_x/STW5C6N_s96.pt rglru-H192-k4-c1536-g80 96 7.5 ) &
sleep 40
( ft SPV_kd0 runs_x/STW5C6N_s96.pt rglru-H192-k4-c1536-g80 96 0.0001 ) &
wait
st SPEC8_DONE
