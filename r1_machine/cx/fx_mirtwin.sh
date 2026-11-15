#!/bin/bash
# fit-only twins of the CT4 teacher to settle the r1/r2 net choice like for like: mirrored student (as PW5CT4MF, bid/ask mirror on r1-r3) against the unmirrored STW5CT4N_s96,
# plus a second seed of the unmirrored one (seed noise of the comparison).  Same recipe otherwise (fit only, 8 epochs, seed 96 / 197).
cd /workspace/cx; PY=/venv/main/bin/python
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=4 CX_EVAL_BS=12 CX_NOPIN=1 CX_FASTSCAN=1
LOG=logs/fx_mirtwin.log; st() { echo "$1 $(date -u +%FT%TZ)" >> $LOG; }
T=/workspace/tch_oof/ct4/train_tchCT4.npy
W5="--layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 --kd 30 --kdreg 1.0,0.75,0.75,2.0 --save_all_evals 0"
stu() { n=$1; seed=$2; shift 2
  $PY -u agy_exp/train_wlob5.py --name $n --cell rglru-H192-k4-c1536-g80 $W5 "$@" --odrop 0.04 --ema 0.995 --epochs 8.0 --wd 0.015 --seed $seed --evals 1 --outdir /workspace/cx/runs_x --addvalid "" --vrep 0 --teacher $T > logs/$n.log 2>&1
  if grep -q "^DONE" logs/$n.log && [ -s runs_x/$n.pt ]; then $PY fx_infer_hold.py $n=runs_x/$n.pt >> $LOG 2>&1; $PY infer_w5.py $n runs_x/$n.pt amp >> $LOG 2>&1; st "MT_OK $n"; else st "MT_FAIL $n"; fi; }
st MT_START
( stu STW5CT4MN_s96 96 --mirror exact --pmirror 0.5 --mirreg 1,2,3 ) &
sleep 60
( stu STW5CT4N_s197 197 --mirror "" ) &
wait
st MT_DONE
