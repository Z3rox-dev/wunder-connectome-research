#!/bin/bash
# r1 (session Fable): production mirror-distilled WL3 student from Claude-1's CT teacher (same recipe/seed as PW3CT_s96 + mirror r1-r3), then the F-step with CTF.
cd /workspace/cx
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=4 CX_EVAL_BS=16 CX_FASTSCAN=1
PY=/venv/main/bin/python; OUTP=/workspace/cx/runs_p; ST=/workspace/cx/logs/fb_status.txt; mkdir -p $OUTP
run() { n=$1; shift; for try in 1 2 3; do grep -q "^DONE" logs/$n.log 2>/dev/null && return 0; "$@" > logs/$n.log 2>&1; grep -q "^DONE" logs/$n.log && return 0; echo "$n try $try failed $(date -u +%FT%TZ)" >> $ST; done; return 1; }
W3="--cell rglru-H192-k4-c1536 --um_var 3 --hz 3 --hzt 5,20 --hzg 0.25 --hzm 0.5 --tdb 1.0 --kd 30 --kdreg 1.0,0.75,0.75,2.0 --save_all_evals 0"
MIR="--mirror exact --pmirror 0.5 --mirreg 1,2,3"
T=/dev/shm/tch/train_tchCT.npy; TF=/dev/shm/tch/train_tchCTF.npy
[ -f $TF ] || $PY -c "import numpy as np; np.save('$TF', np.zeros(1, np.float16))"
echo "PM3_START $(date -u +%FT%TZ)" >> $ST
run PW3CTM_s96 $PY agy_exp/train_wlob3_fb.py --name PW3CTM_s96 --outdir $OUTP $W3 --odrop 0.04 --epochs 8 --wd 0.015 --addvalid all --vrep 3 --subset data/subset_all.npy --teacher $T $MIR --seed 96 --evals 1 \
  && run PW3CTMF_s96 $PY agy_exp/train_wlob3_fb.py --name PW3CTMF_s96 --outdir $OUTP $W3 --odrop 0.03 --ema 0.98 --epochs 3 --lr 0.0002 --wd 0.01 --addvalid v1 --vrep 1 --validonly all --teacher $TF --init $OUTP/PW3CTM_s96.pt --seed 96 --evals 1
grep -q "^DONE" logs/PW3CTMF_s96.log && echo "PM3_DONE $(date -u +%FT%TZ)" >> $ST || echo "PM3_FAIL $(date -u +%FT%TZ)" >> $ST
