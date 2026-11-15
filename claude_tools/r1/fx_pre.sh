#!/bin/bash
# Production-like comparison on HOLD of the specialist's starting point (RG, r3): twin -> F (all valid, teacher CT3F, 3 epochs) -> specialist   against   twin -> specialist,
# both specialists trained like production (fit_r3 + ALL valid r3 sequences, train teacher CT6 / valid teacher CT3F).  V2 is in sample here: hold only.  ONE lane (two productions are running).
cd /workspace/cx; PY=/venv/main/bin/python
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=4 CX_EVAL_BS=12 CX_NOPIN=1 CX_FASTSCAN=1
LOG=logs/fx_spec.log; st() { echo "$1 $(date -u +%FT%TZ)" >> $LOG; }
W5="--layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 --kd 30 --kdreg 1.0,0.75,0.75,2.0 --save_all_evals 0"
RG80=rglru-H192-k4-c1536-g80; TSP=/workspace/tch_oof/sp6/train_tchSP6.npy
inf() { if grep -q "^DONE" logs/$1.log && [ -s runs_x/$1.pt ]; then $PY fx_infer_hold.py $1=runs_x/$1.pt >> $LOG 2>&1; st "SPEC_OK $1"; else st "SPEC_FAIL $1"; fi; }
st PRE_START
$PY -u agy_exp/train_wlob5.py --name FPW_C6_s96 --outdir /workspace/cx/runs_x --cell $RG80 $W5 --mirror "" --odrop 0.03 --ema 0.98 --epochs 3.0 --lr 0.0002 --wd 0.01 --addvalid v1 --vrep 1 --validonly all --teacher /dev/shm/tch/train_tchCT3F.npy --init runs_x/STW5C6N_s96.pt --seed 96 --evals 1 > logs/FPW_C6_s96.log 2>&1; inf FPW_C6_s96
sp() { n=$1; init=$2
  CX_VREG=3 $PY -u agy_exp/train_wlob5_vr.py --name $n --outdir /workspace/cx/runs_x --cell $RG80 $W5 --mirror "" --odrop 0.03 --ema 0.98 --epochs 4.0 --lr 0.0004 --wd 0.01 --addvalid all --vrep 1 --subset data/fit_r3.npy --teacher $TSP --init $init --seed 96 --evals 1 > logs/$n.log 2>&1; inf $n; }
sp PSP_F_C6_r3b runs_x/FPW_C6_s96.pt
sp PSP_N_C6_r3b runs_x/STW5C6N_s96.pt
st PRE_DONE
$PY fx_lay.py hold 3 B=T_STW5C6N_s96 FB=T_FPW_C6_s96 S=T_SPC6_r3b PF=T_PSP_F_C6_r3b PN=T_PSP_N_C6_r3b GS=T_SPG4_r3b -- BASE=B:1 F_ONLY=FB:1 SPEC_FITONLY=S:1 F_THEN_SPEC=PF:1 SPEC_FROM_BASE=PN:1 PAIR_F_THEN_SPEC=PF:.55+GS:.45 PAIR_SPEC_FROM_BASE=PN:.55+GS:.45
