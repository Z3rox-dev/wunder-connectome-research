#!/bin/bash
# CT6 (CT4 with the labels-only WL5 share on r3 raised to 0.85 on every age cell): fit-only twin STW5C6N_s96 (judge against STW5CT4N_s96, same recipe and seed)
# and, in parallel, the two production students for r3 with agy's CT4 recipe (9 epochs, valid x1, no mirror): PW5CT6_s96 (RG g80) and PW5GCT6_s197 (GLA g60), then their F steps (cross-fitted CT3F).
cd /workspace/cx; PY=/venv/main/bin/python
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=4 CX_EVAL_BS=12 CX_NOPIN=1 CX_FASTSCAN=1
LOG=logs/fx_ct6.log; st() { echo "$1 $(date -u +%FT%TZ)" >> $LOG; }
T=/workspace/tch_oof/ct6/train_tchCT6.npy
[ -s $T ] || { $PY fx_mkct6.py 0.85 >> $LOG 2>&1; }
grep -q "CT6_READY" $LOG && [ -s $T ] && [ -s /workspace/tch_oof/ct6/valid_tchCT6.npy ] || { st "CT6_FAIL teacher"; exit 1; }
st CT6_START
W5="--layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 --kd 30 --kdreg 1.0,0.75,0.75,2.0 --save_all_evals 0"
( n=STW5C6N_s96
  $PY -u agy_exp/train_wlob5.py --name $n --cell rglru-H192-k4-c1536-g80 $W5 --mirror "" --odrop 0.04 --ema 0.995 --epochs 8.0 --wd 0.015 --seed 96 --evals 1 --outdir /workspace/cx/runs_x --addvalid "" --vrep 0 --teacher $T > logs/$n.log 2>&1
  if grep -q "^DONE" logs/$n.log && [ -s runs_x/$n.pt ]; then $PY fx_infer_hold.py $n=runs_x/$n.pt >> $LOG 2>&1; $PY infer_w5.py $n runs_x/$n.pt amp >> $LOG 2>&1; st "CT6_OK $n"; else st "CT6_FAIL $n"; fi ) &
sleep 60
prod() { n=$1; cell=$2; seed=$3
  $PY -u agy_exp/train_wlob5.py --name $n --cell $cell $W5 --mirror "" --odrop 0.04 --ema 0.995 --epochs 9.0 --wd 0.015 --seed $seed --evals 2 --outdir /workspace/cx/runs_x --addvalid all --vrep 1 --subset data/subset_all.npy --teacher $T > logs/$n.log 2>&1
  grep -q "^DONE" logs/$n.log && [ -s runs_x/$n.pt ] || { st "CT6_FAIL $n"; return 1; }
  st "CT6_OK $n"; f=${n/CT6/CT6F}
  $PY -u agy_exp/train_wlob5.py --name $f --outdir /workspace/cx/runs_x --cell $cell $W5 --mirror "" --odrop 0.03 --ema 0.98 --epochs 3.0 --lr 0.0002 --wd 0.01 --addvalid v1 --vrep 1 --validonly all --teacher /dev/shm/tch/train_tchCT3F.npy --init runs_x/$n.pt --seed $seed --evals 1 > logs/$f.log 2>&1
  grep -q "^DONE" logs/$f.log && [ -s runs_x/$f.pt ] && st "CT6_OK $f" || st "CT6_FAIL $f"; }
( prod PW5CT6_s96 rglru-H192-k4-c1536-g80 96 ) &
sleep 60
( prod PW5GCT6_s197 gla-H6-k8-d32-c1536-g60 197 ) &
wait
st CT6_DONE
