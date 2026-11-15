#!/bin/bash
# CT8 = CT4 with the labels-only WL5 share on r3 raised to 1.0 on every age cell (pure RG + GLA labels-only ensemble as the r3 teacher).  The step CT4 -> CT6 (.85) was confirmed by the site.
# In parallel: fit-only twin STW5C8N_s96 (judge on hold against STW5C6N_s96), production RG student PW5CT8_s96 (+F), and the fit-only GLA twin of CT6 STW5GC6N_s197 (judge of the GLA partner).
cd /workspace/cx; PY=/venv/main/bin/python
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=4 CX_EVAL_BS=12 CX_NOPIN=1 CX_FASTSCAN=1
LOG=logs/fx_ct8.log; st() { echo "$1 $(date -u +%FT%TZ)" >> $LOG; }
rm -f /workspace/tch_oof/ct7/train_tchCT7.npy /workspace/tch_oof/ct7/valid_tchCT7.npy
T8=/workspace/tch_oof/ct8/train_tchCT8.npy; T6=/workspace/tch_oof/ct6/train_tchCT6.npy
if [ ! -s $T8 ]; then sed -e "s#/workspace/tch_oof/ct6/#/workspace/tch_oof/ct8/#; s#_tchCT6.npy#_tchCT8.npy#; s#CT6_READY#CT8_READY#" fx_mkct6.py > fx_mkct8.py; $PY fx_mkct8.py 1.0 >> $LOG 2>&1; fi
grep -q "CT8_READY" $LOG && [ -s $T8 ] && [ -s /workspace/tch_oof/ct8/valid_tchCT8.npy ] || { st "CT8_FAIL teacher"; exit 1; }
st CT8_START
W5="--layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 --kd 30 --kdreg 1.0,0.75,0.75,2.0 --save_all_evals 0"
twin() { n=$1; cell=$2; seed=$3; t=$4
  $PY -u agy_exp/train_wlob5.py --name $n --cell $cell $W5 --mirror "" --odrop 0.04 --ema 0.995 --epochs 8.0 --wd 0.015 --seed $seed --evals 1 --outdir /workspace/cx/runs_x --addvalid "" --vrep 0 --teacher $t > logs/$n.log 2>&1
  if grep -q "^DONE" logs/$n.log && [ -s runs_x/$n.pt ]; then $PY fx_infer_hold.py $n=runs_x/$n.pt >> $LOG 2>&1; $PY infer_w5.py $n runs_x/$n.pt amp >> $LOG 2>&1; st "CT8_OK $n"; else st "CT8_FAIL $n"; fi; }
prod() { n=$1; cell=$2; seed=$3; t=$4
  $PY -u agy_exp/train_wlob5.py --name $n --cell $cell $W5 --mirror "" --odrop 0.04 --ema 0.995 --epochs 9.0 --wd 0.015 --seed $seed --evals 2 --outdir /workspace/cx/runs_x --addvalid all --vrep 1 --subset data/subset_all.npy --teacher $t > logs/$n.log 2>&1
  grep -q "^DONE" logs/$n.log && [ -s runs_x/$n.pt ] || { st "CT8_FAIL $n"; return 1; }
  st "CT8_OK $n"; f=${n/CT8/CT8F}
  $PY -u agy_exp/train_wlob5.py --name $f --outdir /workspace/cx/runs_x --cell $cell $W5 --mirror "" --odrop 0.03 --ema 0.98 --epochs 3.0 --lr 0.0002 --wd 0.01 --addvalid v1 --vrep 1 --validonly all --teacher /dev/shm/tch/train_tchCT3F.npy --init runs_x/$n.pt --seed $seed --evals 1 > logs/$f.log 2>&1
  grep -q "^DONE" logs/$f.log && [ -s runs_x/$f.pt ] && st "CT8_OK $f" || st "CT8_FAIL $f"; }
( twin STW5C8N_s96 rglru-H192-k4-c1536-g80 96 $T8 ) &
sleep 60
( prod PW5CT8_s96 rglru-H192-k4-c1536-g80 96 $T8 ) &
sleep 60
( twin STW5GC6N_s197 gla-H6-k8-d32-c1536-g60 197 $T6 ) &
wait
st CT8_DONE
