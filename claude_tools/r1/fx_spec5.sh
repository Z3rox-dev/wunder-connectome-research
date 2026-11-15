#!/bin/bash
# (1) weight soups of strong r3 specialists fine-tuned with different seeds from the same twin; (2) sub-market specialists inside r3 (clusters c0/c1/c2), fine-tuned from the strong r3 specialist
cd /workspace/cx; PY=/venv/main/bin/python
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=4 CX_EVAL_BS=12 CX_NOPIN=1 CX_FASTSCAN=1
LOG=logs/fx_spec.log; st() { echo "$1 $(date -u +%FT%TZ)" >> $LOG; }
ntr() { ps -eo args | grep -E "^/venv/main/bin/python (-u )?(agy_exp/train_wlob5(_vr)?.py|train.py) --name" | wc -l; }
waitslot() { sleep $1; while [ "$(ntr)" -ge 3 ]; do sleep 20; done; }
$PY - <<'PY'
import numpy as np, sys
sys.path.insert(0, '/workspace/cx')
from common import splits
D = '/workspace/cx/data/'; UN = np.array([.125, .241, .469, .657]); R = np.argmin(np.abs(np.load(D + 'train_unit.npy')[:, None] - UN[None]), 1); fit = np.sort(splits()['fit']); C = np.load(D + 'lt_cluster_train.npy')
for k in range(3): s = fit[(R[fit] == 3) & (C[fit] == k)]; np.save(D + f'fit_r3c{k}.npy', s); print('fit r3 c%d' % k, len(s))
PY
W5="--layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 --kd 30 --kdreg 1.0,0.75,0.75,2.0 --save_all_evals 0"
T6=/workspace/tch_oof/ct6/train_tchCT6.npy; RG=rglru-H192-k4-c1536-g80
ft() { n=$1; base=$2; sub=$3; ep=$4; lr=$5; seed=$6
  $PY -u agy_exp/train_wlob5.py --name $n --outdir /workspace/cx/runs_x --cell $RG $W5 --mirror "" --odrop 0.03 --ema 0.98 --epochs $ep --lr $lr --wd 0.01 --addvalid "" --vrep 0 --subset $sub --teacher $T6 --init $base --seed $seed --evals 1 > logs/$n.log 2>&1
  if grep -q "^DONE" logs/$n.log && [ -s runs_x/$n.pt ]; then inf $n; st "SPEC_OK $n"; else st "SPEC_FAIL $n"; fi; }
inf() { $PY fx_infer_hold.py $1=runs_x/$1.pt >> $LOG 2>&1; $PY infer_w5.py $1 runs_x/$1.pt amp >> $LOG 2>&1; }
st SPEC5_START
( waitslot 5; ft SPC6_r3b_s97 runs_x/STW5C6N_s96.pt data/fit_r3.npy 4.0 0.0004 97
  waitslot 5; ft SPC6_r3c0 runs_x/SPC6_r3b.pt data/fit_r3c0.npy 2.0 0.0002 96
  waitslot 5; ft SPC6_r3c1 runs_x/SPC6_r3b.pt data/fit_r3c1.npy 3.0 0.0002 96 ) &
( waitslot 100; ft SPC6_r3b_s98 runs_x/STW5C6N_s96.pt data/fit_r3.npy 4.0 0.0004 98
  waitslot 5; ft SPC6_r3c2 runs_x/SPC6_r3b.pt data/fit_r3c2.npy 3.0 0.0002 96 ) &
wait
if [ -s runs_x/SPC6_r3b_s97.pt ] && [ -s runs_x/SPC6_r3b_s98.pt ]; then
  $PY fx_soup.py runs_x/SPC6_r3soup3.pt runs_x/SPC6_r3b.pt runs_x/SPC6_r3b_s97.pt runs_x/SPC6_r3b_s98.pt >> $LOG 2>&1 && inf SPC6_r3soup3
  $PY fx_soup.py runs_x/SPC6_r3soup2.pt runs_x/SPC6_r3b.pt runs_x/SPC6_r3b_s97.pt >> $LOG 2>&1 && inf SPC6_r3soup2
fi
if [ -s /dev/shm/pred/SPC6_r3c0.npy ] && [ -s /dev/shm/pred/SPC6_r3c1.npy ] && [ -s /dev/shm/pred/SPC6_r3c2.npy ]; then
  $PY fx_clu_comb.py SPC6_r3clu SPC6_r3b SPC6_r3c0 SPC6_r3c1 SPC6_r3c2 >> $LOG 2>&1 && rm -f /dev/shm/pred/SPC6_r3c0.npy /dev/shm/pred/SPC6_r3c1.npy /dev/shm/pred/SPC6_r3c2.npy
fi
st SPEC5_DONE
