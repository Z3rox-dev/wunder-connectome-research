#!/bin/bash
# Production ORDER check: production nets get the F step (valid-only fine-tune) BEFORE the regime specialisation, the twins so far had no F step.
# Honest replica: twin (fit only) -> F step on V1 only with the clean valid teacher (valid_tchHF) -> regime specialist on fit_r + V1_r (valid teacher HF, train teacher CT6).  Judges: V2 (valid period) and hold.
# Question: does the specialisation after F keep the valid-period benefit of F?   Three fixed lanes.
cd /workspace/cx; PY=/venv/main/bin/python
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=4 CX_EVAL_BS=12 CX_NOPIN=1 CX_FASTSCAN=1
LOG=logs/fx_spec.log; st() { echo "$1 $(date -u +%FT%TZ)" >> $LOG; }
mkdir -p /workspace/tch_oof/sph; ln -sfn /workspace/tch_oof/ct6/train_tchCT6.npy /workspace/tch_oof/sph/train_tchSPH.npy; ln -sfn /workspace/tch_oof/valid_tchHF.npy /workspace/tch_oof/sph/valid_tchSPH.npy
W5="--layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 --kd 30 --kdreg 1.0,0.75,0.75,2.0 --save_all_evals 0"
RG80=rglru-H192-k4-c1536-g80; GLA=gla-H6-k8-d32-c1536-g60; MIR="--mirror exact --pmirror 0.5 --mirreg 1,2,3"
inf() { if grep -q "^DONE" logs/$1.log && [ -s runs_x/$1.pt ]; then $PY fx_infer_hold.py $1=runs_x/$1.pt >> $LOG 2>&1; $PY infer_w5.py $1 runs_x/$1.pt amp >> $LOG 2>&1; st "SPEC_OK $1"; else st "SPEC_FAIL $1"; fi; }
fstep() { n=$1; init=$2; cell=$3; seed=$4; shift 4
  $PY -u agy_exp/train_wlob5.py --name $n --outdir /workspace/cx/runs_x --cell $cell $W5 "$@" --odrop 0.03 --ema 0.98 --epochs 3.0 --lr 0.0002 --wd 0.01 --addvalid v1 --vrep 1 --validonly v1 --teacher /workspace/tch_oof/train_tchHF.npy --init $init --seed $seed --evals 1 > logs/$n.log 2>&1; inf $n; }
spec() { n=$1; init=$2; r=$3; cell=$4; seed=$5; ep=$6; lr=$7; shift 7
  CX_VREG=$r $PY -u agy_exp/train_wlob5_vr.py --name $n --outdir /workspace/cx/runs_x --cell $cell $W5 "$@" --odrop 0.03 --ema 0.98 --epochs $ep --lr $lr --wd 0.01 --addvalid v1 --vrep 1 --subset data/fit_r$r.npy --teacher /workspace/tch_oof/sph/train_tchSPH.npy --init $init --seed $seed --evals 1 > logs/$n.log 2>&1; inf $n; }
st FCHK_START
( fstep FTW_C6_s96 runs_x/STW5C6N_s96.pt $RG80 96 --mirror ""; spec FSP_C6_r3b runs_x/FTW_C6_s96.pt 3 $RG80 96 4.0 0.0004 --mirror "" ) &
sleep 40
( fstep FTW_G4_s197 audit_wl5/STW5GCT4N_s197.pt $GLA 197 --mirror ""; spec FSP_G4_r3b runs_x/FTW_G4_s197.pt 3 $GLA 197 4.0 0.0004 --mirror "" ) &
sleep 40
( fstep FTW_C4M_s96 runs_x/STW5CT4MN_s96.pt $RG80 96 $MIR; spec FSP_C4M_r2 runs_x/FTW_C4M_s96.pt 2 $RG80 96 2.0 0.0002 $MIR ) &
wait
st FCHK_DONE
