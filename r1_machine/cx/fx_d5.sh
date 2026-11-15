#!/bin/bash
# Day queue 5 (11-15): candidate for the VALID-like branch of r3: twin r3 specialist -> short valid-only fine-tune on the V1 sequences of r3 (clean valid teacher HF), judged on V2 (in period).
# (The same step on all valid sequences was judged on hold only yesterday: -28 there, which is irrelevant for a branch that only sees valid-like sequences.)
cd /workspace/cx; PY=/venv/main/bin/python
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=4 CX_EVAL_BS=12 CX_NOPIN=1 CX_FASTSCAN=1
LOG=logs/fx_spec.log; st() { echo "$1 $(date -u +%FT%TZ)" >> $LOG; }
ntr() { ps -eo args | grep -E "^/venv/main/bin/python (-u )?(agy_exp/train_wlob5(_vr|_vr2)?.py|train.py) --name" | wc -l; }
waitslot() { sleep 3; while [ "$(ntr)" -ge 3 ]; do sleep 10; done; }
W5="--layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 --kdreg 1.0,0.75,0.75,2.0 --save_all_evals 0"
RG80=rglru-H192-k4-c1536-g80; GLA=gla-H6-k8-d32-c1536-g60
fr() { n=$1; init=$2; cell=$3; seed=$4; ep=$5; lr=$6; kd=$7
  CX_VREG=3 $PY -u agy_exp/train_wlob5_vr2.py --name $n --outdir /workspace/cx/runs_x --cell $cell $W5 --kd $kd --mirror "" --odrop 0.03 --ema 0.98 --epochs $ep --lr $lr --wd 0.01 --addvalid v1 --vrep 1 --validonly v1 --teacher /workspace/tch_oof/train_tchHF.npy --init $init --seed $seed --evals 1 > logs/$n.log 2>&1
  if grep -q "^DONE" logs/$n.log && [ -s runs_x/$n.pt ]; then $PY fx_infer_hold.py $n=runs_x/$n.pt >> $LOG 2>&1; $PY infer_w5.py $n runs_x/$n.pt amp >> $LOG 2>&1; st "SPEC_OK $n"; else st "SPEC_FAIL $n"; fi; }
st D5_START
waitslot; fr VSP_C6 runs_x/SPC6_r3b.pt $RG80 96 3.0 0.0002 30
waitslot; fr VSP_G4 runs_x/SPG4_r3b.pt $GLA 197 3.0 0.0002 30
waitslot; fr VSP_C6e8 runs_x/SPC6_r3b.pt $RG80 96 8.0 0.0002 30
waitslot; fr VSP_G4e8 runs_x/SPG4_r3b.pt $GLA 197 8.0 0.0002 30
st D5_DONE
