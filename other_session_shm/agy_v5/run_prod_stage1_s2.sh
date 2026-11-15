#!/bin/bash
set -e
cd /workspace/cx
PY=/workspace/cx_lit_dae_nov09_env/bin/python
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 CX_EVAL_BS=16 CX_NOPIN=1 CX_FASTSCAN=1
export TMPDIR=/dev/shm/agy_v5/tmp
mkdir -p "$TMPDIR" /dev/shm/agy_v5/{prod_runs,logs,tch}
RUNS=/dev/shm/agy_v5/prod_runs
LOGS=/dev/shm/agy_v5/logs
TCH=/dev/shm/agy_v5/tch
SLOG=$LOGS/prod_stage1_s2.status
st() { echo "$1 $(date -u +%FT%TZ)" >> "$SLOG"; }

RG=rglru-H192-k4-c1536-g80
GLA=gla-H6-k8-d32-c1536-g60
MAX_JOBS=${MAX_JOBS:-2}
ntr() { ps -eo args | grep -E "agy_exp/train_wlob5_spec\.py --name" | grep -v grep | wc -l; }
waitslot() { sleep "$1"; while [ "$(ntr)" -ge "$MAX_JOBS" ]; do sleep 6; done; }

run_job() {
  local nm=$1; shift
  if [ -s "$RUNS/$nm.pt" ] && grep -q "^DONE" "$LOGS/$nm.log" 2>/dev/null; then
    st "SKIP $nm"
    return 0
  fi
  st "START $nm"
  if $PY -u agy_exp/train_wlob5_spec.py --name "$nm" --outdir "$RUNS" "$@" > "$LOGS/$nm.log" 2>&1; then
    if grep -q "^DONE" "$LOGS/$nm.log" && [ -s "$RUNS/$nm.pt" ]; then
      st "OK $nm"
      return 0
    fi
  fi
  st "FAIL $nm"
  return 1
}

ln -sf "$TCH/valid_tchCT6.npy" "$TCH/valid_tchSPEC_PROD.npy"
st PROD_STAGE1_START

INIT_RG=/dev/shm/agy_cks/PW5CT6_s96.pt
INIT_GLA=/dev/shm/agy_cks/PW5GCT4_s197.pt
INIT_M=/dev/shm/agy_spec/runs/PW5CT4MF_s96.pt

(
  waitslot 0
  run_job PROD_OOF_RG_r3_h0 --cell $RG --layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 --kd 15 --kdreg 1.0,0.75,0.75,2.0 --odrop 0.03 --ema 0.98 --wd 0.01 --save_all_evals 0 --addvalid "" --vrep 0 --mirror "" --subset $TCH/all_r3_h0.npy --teacher $TCH/train_tchCT6.npy --init $INIT_RG --epochs 4.0 --lr 4e-4 --w15 0.55,0.00,0.35,0.68 --eval_reg 3 --seed 96 --evals 1
  waitslot 1
  run_job PROD_OOF_GLA_r3_h0 --cell $GLA --layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 --kd 15 --kdreg 1.0,0.75,0.75,2.0 --odrop 0.03 --ema 0.98 --wd 0.01 --save_all_evals 0 --addvalid "" --vrep 0 --mirror "" --subset $TCH/all_r3_h0.npy --teacher $TCH/train_tchCT6.npy --init $INIT_GLA --epochs 4.0 --lr 4e-4 --w15 0.55,0.00,0.35,0.68 --eval_reg 3 --seed 197 --evals 1
  waitslot 1
  run_job PROD_OOF_M_r2_h0 --cell $RG --layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 --kd 30 --kdreg 1.0,0.75,0.75,2.0 --odrop 0.03 --ema 0.98 --wd 0.01 --save_all_evals 0 --addvalid "" --vrep 0 --mirror exact --pmirror 0.5 --mirreg 1,2,3 --subset $TCH/all_r2_h0.npy --teacher $TCH/train_tchCT6.npy --init $INIT_M --epochs 2.5 --lr 3e-4 --w15 0.55,0.00,0.15,0.85 --eval_reg 2 --seed 96 --evals 1
) &

(
  waitslot 2
  run_job PROD_OOF_RG_r3_h1 --cell $RG --layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 --kd 15 --kdreg 1.0,0.75,0.75,2.0 --odrop 0.03 --ema 0.98 --wd 0.01 --save_all_evals 0 --addvalid "" --vrep 0 --mirror "" --subset $TCH/all_r3_h1.npy --teacher $TCH/train_tchCT6.npy --init $INIT_RG --epochs 4.0 --lr 4e-4 --w15 0.55,0.00,0.35,0.68 --eval_reg 3 --seed 96 --evals 1
  waitslot 1
  run_job PROD_OOF_GLA_r3_h1 --cell $GLA --layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 --kd 15 --kdreg 1.0,0.75,0.75,2.0 --odrop 0.03 --ema 0.98 --wd 0.01 --save_all_evals 0 --addvalid "" --vrep 0 --mirror "" --subset $TCH/all_r3_h1.npy --teacher $TCH/train_tchCT6.npy --init $INIT_GLA --epochs 4.0 --lr 4e-4 --w15 0.55,0.00,0.35,0.68 --eval_reg 3 --seed 197 --evals 1
  waitslot 1
  run_job PROD_OOF_M_r2_h1 --cell $RG --layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 --kd 30 --kdreg 1.0,0.75,0.75,2.0 --odrop 0.03 --ema 0.98 --wd 0.01 --save_all_evals 0 --addvalid "" --vrep 0 --mirror exact --pmirror 0.5 --mirreg 1,2,3 --subset $TCH/all_r2_h1.npy --teacher $TCH/train_tchCT6.npy --init $INIT_M --epochs 2.5 --lr 3e-4 --w15 0.55,0.00,0.15,0.85 --eval_reg 2 --seed 96 --evals 1
) &

wait
st PROD_STAGE1_DONE
