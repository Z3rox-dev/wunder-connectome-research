#!/bin/bash
# Day queue 2b (11-15): teacher weight above 30 in the specialist stage of the SMALL regimes (fit-only twins; judged on hold and on all valid = next period).
#   order by weight in the metric: r0 gate partner, r1, r2; first kd 60 (mild recipes as in production), then kd 120, then the strong recipe (4 ep, lr 4e-4) at kd 60.
cd /workspace/cx; PY=/venv/main/bin/python
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=4 CX_EVAL_BS=12 CX_NOPIN=1 CX_FASTSCAN=1
LOG=logs/fx_spec.log; st() { echo "$1 $(date -u +%FT%TZ)" >> $LOG; }
ntr() { ps -eo args | grep -E "^/venv/main/bin/python (-u )?(agy_exp/train_wlob5(_vr|_vr2)?.py|train.py) --name" | wc -l; }
waitslot() { sleep 5; while [ "$(ntr)" -ge 3 ]; do sleep 15; done; }
W5="--layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 --kdreg 1.0,0.75,0.75,2.0 --save_all_evals 0"
ft() { n=$1; base=$2; r=$3; t=$4; ep=$5; lr=$6; kd=$7; shift 7
  $PY -u agy_exp/train_wlob5.py --name $n --outdir /workspace/cx/runs_x --cell rglru-H192-k4-c1536-g80 $W5 --kd $kd "$@" --odrop 0.03 --ema 0.98 --epochs $ep --lr $lr --wd 0.01 --addvalid "" --vrep 0 --subset data/fit_r$r.npy --teacher $t --init $base --seed 96 --evals 1 > logs/$n.log 2>&1
  if grep -q "^DONE" logs/$n.log && [ -s runs_x/$n.pt ]; then $PY fx_infer_hold.py $n=runs_x/$n.pt >> $LOG 2>&1; $PY infer_w5.py $n runs_x/$n.pt amp >> $LOG 2>&1; $PY infer_w5_v1.py $n runs_x/$n.pt >> $LOG 2>&1; st "SPEC_OK $n"; else st "SPEC_FAIL $n"; fi; }
T4=/workspace/tch_oof/ct4/train_tchCT4.npy; MIR="--mirror exact --pmirror 0.5 --mirreg 1,2,3"
st D2B_START
waitslot; ft SPC4_r0_kd60 audit_wl5/STW5CT4N_s96.pt 0 $T4 3.0 0.0002 60 --mirror ""
waitslot; ft SPC4M_r1_kd60 runs_x/STW5CT4MN_s96.pt 1 $T4 3.0 0.0002 60 $MIR
waitslot; ft SPC4M_r2_kd60 runs_x/STW5CT4MN_s96.pt 2 $T4 2.0 0.0002 60 $MIR
waitslot; ft SPC4_r0_kd120 audit_wl5/STW5CT4N_s96.pt 0 $T4 3.0 0.0002 120 --mirror ""
waitslot; ft SPC4M_r1_kd120 runs_x/STW5CT4MN_s96.pt 1 $T4 3.0 0.0002 120 $MIR
waitslot; ft SPC4_r0_s60 audit_wl5/STW5CT4N_s96.pt 0 $T4 4.0 0.0004 60 --mirror ""
waitslot; ft SPC4M_r1_s60 runs_x/STW5CT4MN_s96.pt 1 $T4 4.0 0.0004 60 $MIR
waitslot; ft SPC4M_r2_kd120 runs_x/STW5CT4MN_s96.pt 2 $T4 2.0 0.0002 120 $MIR
st D2B_DONE
