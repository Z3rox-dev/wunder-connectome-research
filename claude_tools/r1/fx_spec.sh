#!/bin/bash
# Regime specialists by SHORT fine-tuning of a fit-only twin on the fit sequences of one regime (2 epochs, lr 2e-4, same teacher): does a per-regime copy beat the generalist on that regime?
# Judged on hold (and V2) against the twin it starts from.  No inference cost in a package (each regime would simply use its own copy).
cd /workspace/cx; PY=/venv/main/bin/python
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=4 CX_EVAL_BS=12 CX_NOPIN=1 CX_FASTSCAN=1
LOG=logs/fx_spec.log; st() { echo "$1 $(date -u +%FT%TZ)" >> $LOG; }
ntr() { ps -eo args | grep -E "^/venv/main/bin/python (-u )?(agy_exp/train_wlob5.py|train.py) --name" | wc -l; }
waitslot() { sleep 5; while [ "$(ntr)" -ge 3 ]; do sleep 20; done; }
$PY - <<'PY'
import numpy as np, sys
sys.path.insert(0, '/workspace/cx')
from common import splits
UN = np.array([.125, .241, .469, .657]); R = np.argmin(np.abs(np.load('/workspace/cx/data/train_unit.npy')[:, None] - UN[None]), 1); fit = np.sort(splits()['fit'])
for r in range(4): np.save(f'/workspace/cx/data/fit_r{r}.npy', fit[R[fit] == r]); print('fit r%d' % r, int((R[fit] == r).sum()))
PY
W5="--layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 --kd 30 --kdreg 1.0,0.75,0.75,2.0 --save_all_evals 0"
ft() { n=$1; base=$2; r=$3; t=$4; ep=$5; lr=$6; shift 6
  $PY -u agy_exp/train_wlob5.py --name $n --outdir /workspace/cx/runs_x --cell rglru-H192-k4-c1536-g80 $W5 "$@" --odrop 0.03 --ema 0.98 --epochs $ep --lr $lr --wd 0.01 --addvalid "" --vrep 0 --subset data/fit_r$r.npy --teacher $t --init $base --seed 96 --evals 1 > logs/$n.log 2>&1
  if grep -q "^DONE" logs/$n.log && [ -s runs_x/$n.pt ]; then $PY fx_infer_hold.py $n=runs_x/$n.pt >> $LOG 2>&1; $PY infer_w5.py $n runs_x/$n.pt amp >> $LOG 2>&1; st "SPEC_OK $n"; else st "SPEC_FAIL $n"; fi; }
T6=/workspace/tch_oof/ct6/train_tchCT6.npy; T4=/workspace/tch_oof/ct4/train_tchCT4.npy
st SPEC_START
waitslot; ft SPC6_r3 runs_x/STW5C6N_s96.pt 3 $T6 2.0 0.0002 --mirror ""
waitslot; ft SPC4_r0 audit_wl5/STW5CT4N_s96.pt 0 $T4 3.0 0.0002 --mirror ""
waitslot; ft SPC4_r1 audit_wl5/STW5CT4N_s96.pt 1 $T4 3.0 0.0002 --mirror ""
waitslot; ft SPC4M_r2 runs_x/STW5CT4MN_s96.pt 2 $T4 2.0 0.0002 --mirror exact --pmirror 0.5 --mirreg 1,2,3
waitslot; ft SPC6_r3b runs_x/STW5C6N_s96.pt 3 $T6 4.0 0.0004 --mirror ""
st SPEC_DONE
