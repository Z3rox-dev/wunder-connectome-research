#!/bin/bash
# Day queue 10 (11-15): at kd 1000 the student copies the teacher -> which teacher mixture generalises best to the next period on r3?  RG twins, strong specialist, kd 1000, with the
# teachers CT8 (labels-only WL5 share 1.0 on r3), CT4 (share .35-.65), CT2 (no WL5 members).  Reference: SPV_kd1000 (CT6, share .85).  One at a time, waits for a free slot.
. /workspace/cx/fx_pspec_lib.sh
LOG=logs/fx_spec.log; st() { echo "$1 $(date -u +%FT%TZ)" >> $LOG; }
ntr() { ps -eo args | grep -E "^/venv/main/bin/python (-u )?(agy_exp/train_wlob5(_vr|_vr2)?.py|train.py) --name" | wc -l; }
waitslot() { sleep 9; while [ "$(ntr)" -ge 3 ]; do sleep 12; done; }
WT="--layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 --kdreg 1.0,0.75,0.75,2.0 --save_all_evals 0"
RG80=rglru-H192-k4-c1536-g80
inf2() { if grep -q "^DONE" logs/$1.log && [ -s runs_x/$1.pt ]; then $PY fx_infer_hold.py $1=runs_x/$1.pt >> $LOG 2>&1; $PY infer_w5.py $1 runs_x/$1.pt amp >> $LOG 2>&1; $PY infer_w5_v1.py $1 runs_x/$1.pt >> $LOG 2>&1; st "SPEC_OK $1"; else st "SPEC_FAIL $1"; fi; }
tw() { n=$1; tch=$2
  waitslot
  $PY -u agy_exp/train_wlob5.py --name $n --outdir /workspace/cx/runs_x --cell $RG80 $WT --mirror "" --kd 1000 --odrop 0.03 --ema 0.98 --epochs 4.0 --lr 0.0004 --wd 0.01 --addvalid "" --vrep 0 --subset data/fit_r3.npy --teacher $tch --init runs_x/STW5C6N_s96.pt --seed 96 --evals 1 > logs/$n.log 2>&1; inf2 $n; }
st D10_START
tw SPV_kd1000_t8 /workspace/tch_oof/ct8/train_tchCT8.npy
tw SPV_kd1000_t4 /workspace/tch_oof/ct4/train_tchCT4.npy
tw SPV_kd1000_t2 /dev/shm/tch/train_tchCT2.npy
st D10_DONE
