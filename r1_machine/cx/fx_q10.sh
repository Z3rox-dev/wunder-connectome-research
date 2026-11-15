#!/bin/bash
# Night queue, twins for the "train period" direction (hold judge decides; V2 printed for the trade-off).  Two lanes here, the third lane is kept for production.
#  lane 1: F step of the minGRU r0 pair (does the valid-only step cost on hold like it does for WL5?), then kd 15 versions of the mild specialists of r2 / r1 / r0
#  lane 2: r3 RG specialist with a larger weight on the correlation loss (wcw 3), then kd 15 + wcw 3
cd /workspace/cx; PY=/venv/main/bin/python
LOG=logs/fx_spec.log; st() { echo "$1 $(date -u +%FT%TZ)" >> $LOG; }
for i in $(seq 1 400); do grep -q "SPEC8_DONE" $LOG && break; sleep 15; done
st Q10_START
( export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=4 CX_EVAL_BS=16 WLOB_STALE2=0 CX_QTD=1 CX_FASTSCAN=1; unset CX_NOPIN
  C="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --maskfloor 0.1 --kd 30 --dist 1.0 --unmix 1 --sside 48 --hier 128 --kdreg 0.5,0.5,0.5,2 --compile 1 --fast 1 --graph 1"
  mf() { n=$1; tick=$2; nb=$3; init=$4
    $PY train.py --name $n $C --epochs 3 --lr 0.0002 --validonly all --vrep 1 --evals 1 --seed 7 --teacher /dev/shm/tch/train_tchCT3F.npy --tick $tick --nb $nb --init $init > logs/$n.log 2>&1
    if grep -q "^DONE" logs/$n.log && [ -s runs/$n.pt ]; then $PY fx_infer_hold.py $n=runs/$n.pt >> $LOG 2>&1; st "SPEC_OK $n"; else st "SPEC_FAIL $n"; fi; }
  mf MA15CT4NF_s96 3 15 runs/MA15CT4N_s96_last.pt; mf MA25CT4NF_s197 1 25 runs/MA25CT4N_s197_last.pt
  export CX_EVAL_BS=12 CX_NOPIN=1; unset WLOB_STALE2 CX_QTD
  W="--layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 --kdreg 1.0,0.75,0.75,2.0 --save_all_evals 0"
  T4=/workspace/tch_oof/ct4/train_tchCT4.npy; RG80=rglru-H192-k4-c1536-g80; MIR="--mirror exact --pmirror 0.5 --mirreg 1,2,3"
  ft() { n=$1; base=$2; r=$3; ep=$4; kd=$5; shift 5
    $PY -u agy_exp/train_wlob5.py --name $n --outdir /workspace/cx/runs_x --cell $RG80 $W "$@" --kd $kd --odrop 0.03 --ema 0.98 --epochs $ep --lr 0.0002 --wd 0.01 --addvalid "" --vrep 0 --subset data/fit_r$r.npy --teacher $T4 --init $base --seed 96 --evals 1 > logs/$n.log 2>&1
    if grep -q "^DONE" logs/$n.log && [ -s runs_x/$n.pt ]; then $PY fx_infer_hold.py $n=runs_x/$n.pt >> $LOG 2>&1; $PY infer_w5.py $n runs_x/$n.pt amp >> $LOG 2>&1; st "SPEC_OK $n"; else st "SPEC_FAIL $n"; fi; }
  ft SPC4M_r2_kd15 runs_x/STW5CT4MN_s96.pt 2 2.0 15 $MIR; ft SPC4M_r1_kd15 runs_x/STW5CT4MN_s96.pt 1 3.0 15 $MIR; ft SPC4_r0_kd15 audit_wl5/STW5CT4N_s96.pt 0 3.0 15 --mirror "" ) &
sleep 60
( export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=4 CX_EVAL_BS=12 CX_NOPIN=1 CX_FASTSCAN=1
  W="--layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 --kdreg 1.0,0.75,0.75,2.0 --save_all_evals 0"
  T6=/workspace/tch_oof/ct6/train_tchCT6.npy; RG80=rglru-H192-k4-c1536-g80
  f3() { n=$1; kd=$2; wcw=$3
    $PY -u agy_exp/train_wlob5.py --name $n --outdir /workspace/cx/runs_x --cell $RG80 $W --mirror "" --kd $kd --wcw $wcw --odrop 0.03 --ema 0.98 --epochs 4.0 --lr 0.0004 --wd 0.01 --addvalid "" --vrep 0 --subset data/fit_r3.npy --teacher $T6 --init runs_x/STW5C6N_s96.pt --seed 96 --evals 1 > logs/$n.log 2>&1
    if grep -q "^DONE" logs/$n.log && [ -s runs_x/$n.pt ]; then $PY fx_infer_hold.py $n=runs_x/$n.pt >> $LOG 2>&1; $PY infer_w5.py $n runs_x/$n.pt amp >> $LOG 2>&1; st "SPEC_OK $n"; else st "SPEC_FAIL $n"; fi; }
  f3 SPV_wcw3 30 3.0; f3 SPV_kd15wcw3 15 3.0 ) &
wait
st Q10_DONE
