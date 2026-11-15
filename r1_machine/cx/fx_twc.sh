#!/bin/bash
# Lock-aware twin job: continue / fine-tune a twin with pure distillation.   usage: fx_twc.sh NAME INIT REG CELLTAG TEACHER EPOCHS LR [extra trainer args]
#   CELLTAG: rg80 | rg60 | gla ;  TEACHER: ct6 | ct4 ;  judged later with fx_fut.py / fx_hj.py (hold + V2 + V1 predictions are written)
cd /workspace/cx; PY=/venv/main/bin/python
LOG=logs/fx_spec.log; st() { echo "$1 $(date -u +%FT%TZ)" >> $LOG; }
ntr() { ps -eo args | grep -E "^/venv/main/bin/python (-u )?(agy_exp/train_wlob5(_vr|_vr2)?.py|train.py) --name" | wc -l; }
LOCK=/tmp/fx_slot.lock
waitslot() { while true; do exec 9>$LOCK; flock 9; if [ "$(ntr)" -lt 3 ]; then return; fi; flock -u 9; sleep 10; done; }
WT="--layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 --kdreg 1.0,0.75,0.75,2.0 --save_all_evals 0"
n=$1; init=$2; r=$3; case $4 in rg80) cell=rglru-H192-k4-c1536-g80;; rg60) cell=rglru-H192-k4-c1536-g60;; gla) cell=gla-H6-k8-d32-c1536-g60;; esac
case $5 in ct6) tch=/workspace/tch_oof/ct6/train_tchCT6.npy;; ct4) tch=/workspace/tch_oof/ct4/train_tchCT4.npy;; esac; ep=$6; lr=$7; shift 7
waitslot
( export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=4 CX_EVAL_BS=12 CX_NOPIN=1 CX_FASTSCAN=1
  $PY -u agy_exp/train_wlob5.py --name $n --outdir /workspace/cx/runs_x --cell $cell $WT "$@" --kd 1000 --odrop 0.03 --ema 0.98 --epochs $ep --lr $lr --wd 0.01 --addvalid "" --vrep 0 --subset data/fit_r$r.npy --teacher $tch --init $init --seed 96 --evals 1 > logs/$n.log 2>&1 ) 9>&- &
sleep 20; flock -u 9; wait
if grep -q "^DONE" logs/$n.log && [ -s runs_x/$n.pt ]; then ( export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=4 CX_EVAL_BS=12 CX_NOPIN=1 CX_FASTSCAN=1; $PY fx_infer_hold.py $n=runs_x/$n.pt >> $LOG 2>&1; $PY infer_w5.py $n runs_x/$n.pt amp >> $LOG 2>&1; $PY infer_w5_v1.py $n runs_x/$n.pt >> $LOG 2>&1 ); st "SPEC_OK $n"; else st "SPEC_FAIL $n"; fi
