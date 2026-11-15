#!/bin/bash
set -e
cd /workspace/cx
PY=/venv/main/bin/python
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=4 CX_EVAL_BS=16 CX_NOPIN=1 CX_FASTSCAN=1
export TMPDIR=/dev/shm/agy_v5/tmp
mkdir -p "$TMPDIR" /dev/shm/agy_v5/{runs,logs,preds,tch,cks,sub}
RUNS=/dev/shm/agy_v5/runs
LOGS=/dev/shm/agy_v5/logs
TCH=/dev/shm/agy_v5/tch
SLOG=$LOGS/v5_oos_main.status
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

st V5_OOS_MAIN_START

# Symlink static splits & teachers from /dev/shm/agy_spec/tch
for f in all_r0 all_r1 all_r2 all_r3 fit_r0 fit_r1 fit_r2 fit_r3 fit_r12 train_tchCT6 valid_tchCT6F; do
  ln -sf "/dev/shm/agy_spec/tch/${f}.npy" "$TCH/${f}.npy"
done
ln -sf "/dev/shm/agy_spec/tch/valid_tchCT6F.npy" "$TCH/valid_tchCT6.npy"

# Step 1B.1: Stratified OOF half splits
$PY -u /dev/shm/agy_v5/make_g2_splits_and_tch.py splits >> "$LOGS/make_g2_splits.log" 2>&1
st OOF_SPLITS_OK

# Stage 1: OOF 2-fold specialist teachers on fit_r3_h{0,1} and fit_r2_h{0,1}
INIT_RG=/workspace/cx/agy_exp/runs/STW5C6N_s96.pt
INIT_GLA=/workspace/cx/agy_exp/runs/STW5GCT4N_s197.pt
INIT_M=/dev/shm/agy_spec/r1_cks/STW5CT4MN_s96.pt

(
  waitslot 0
  run_job OOS_RG_r3_h0 --cell $RG --layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 --kd 15 --kdreg 1.0,0.75,0.75,2.0 --odrop 0.03 --ema 0.98 --wd 0.01 --save_all_evals 0 --addvalid "" --vrep 0 --mirror "" --subset $TCH/fit_r3_h0.npy --teacher $TCH/train_tchCT6.npy --init $INIT_RG --epochs 4.0 --lr 4e-4 --w15 0.55,0.00,0.35,0.68 --eval_reg 3 --seed 96 --evals 1
  waitslot 1
  run_job OOS_GLA_r3_h0 --cell $GLA --layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 --kd 15 --kdreg 1.0,0.75,0.75,2.0 --odrop 0.03 --ema 0.98 --wd 0.01 --save_all_evals 0 --addvalid "" --vrep 0 --mirror "" --subset $TCH/fit_r3_h0.npy --teacher $TCH/train_tchCT6.npy --init $INIT_GLA --epochs 4.0 --lr 4e-4 --w15 0.55,0.00,0.35,0.68 --eval_reg 3 --seed 197 --evals 1
  waitslot 1
  run_job OOS_M_r2_h0 --cell $RG --layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 --kd 30 --kdreg 1.0,0.75,0.75,2.0 --odrop 0.03 --ema 0.98 --wd 0.01 --save_all_evals 0 --addvalid "" --vrep 0 --mirror exact --pmirror 0.5 --mirreg 1,2,3 --subset $TCH/fit_r2_h0.npy --teacher $TCH/train_tchCT6.npy --init $INIT_M --epochs 2.5 --lr 3e-4 --w15 0.55,0.00,0.15,0.85 --eval_reg 2 --seed 96 --evals 1
) &

(
  waitslot 2
  run_job OOS_RG_r3_h1 --cell $RG --layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 --kd 15 --kdreg 1.0,0.75,0.75,2.0 --odrop 0.03 --ema 0.98 --wd 0.01 --save_all_evals 0 --addvalid "" --vrep 0 --mirror "" --subset $TCH/fit_r3_h1.npy --teacher $TCH/train_tchCT6.npy --init $INIT_RG --epochs 4.0 --lr 4e-4 --w15 0.55,0.00,0.35,0.68 --eval_reg 3 --seed 96 --evals 1
  waitslot 1
  run_job OOS_GLA_r3_h1 --cell $GLA --layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 --kd 15 --kdreg 1.0,0.75,0.75,2.0 --odrop 0.03 --ema 0.98 --wd 0.01 --save_all_evals 0 --addvalid "" --vrep 0 --mirror "" --subset $TCH/fit_r3_h1.npy --teacher $TCH/train_tchCT6.npy --init $INIT_GLA --epochs 4.0 --lr 4e-4 --w15 0.55,0.00,0.35,0.68 --eval_reg 3 --seed 197 --evals 1
  waitslot 1
  run_job OOS_M_r2_h1 --cell $RG --layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 --kd 30 --kdreg 1.0,0.75,0.75,2.0 --odrop 0.03 --ema 0.98 --wd 0.01 --save_all_evals 0 --addvalid "" --vrep 0 --mirror exact --pmirror 0.5 --mirreg 1,2,3 --subset $TCH/fit_r2_h1.npy --teacher $TCH/train_tchCT6.npy --init $INIT_M --epochs 2.5 --lr 3e-4 --w15 0.55,0.00,0.15,0.85 --eval_reg 2 --seed 96 --evals 1
) &

wait
st OOF_STAGE1_DONE

# Build Gen-2 OOS teacher
$PY -u /dev/shm/agy_v5/make_g2_splits_and_tch.py build_tch >> "$LOGS/build_tch_oos.log" 2>&1
st G2_TCH_OK

# Stage 2: Gen-2 OOS students on train_tchSPEC_OOS
(
  waitslot 0
  run_job OOS_G2_RG_r3_kd20_s96 --cell $RG --layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 --kd 20 --kdreg 1.0,0.75,0.75,2.0 --odrop 0.03 --ema 0.98 --wd 0.01 --save_all_evals 0 --addvalid "" --vrep 0 --mirror "" --subset $TCH/fit_r3.npy --teacher $TCH/train_tchSPEC_OOS.npy --init $INIT_RG --epochs 4.0 --lr 4e-4 --w15 0.55,0.00,0.35,0.85 --eval_reg 3 --seed 96 --evals 1
  waitslot 1
  run_job OOS_G2_RG_r3_kd12_s98 --cell $RG --layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 --kd 12 --kdreg 1.0,0.75,0.75,2.0 --odrop 0.03 --ema 0.98 --wd 0.01 --save_all_evals 0 --addvalid "" --vrep 0 --mirror "" --subset $TCH/fit_r3.npy --teacher $TCH/train_tchSPEC_OOS.npy --init $INIT_RG --epochs 4.0 --lr 4e-4 --w15 0.55,0.00,0.35,0.85 --eval_reg 3 --seed 98 --evals 1
  waitslot 1
  run_job OOS_G2_GLA_r3_kd20_s96 --cell $GLA --layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 --kd 20 --kdreg 1.0,0.75,0.75,2.0 --odrop 0.03 --ema 0.98 --wd 0.01 --save_all_evals 0 --addvalid "" --vrep 0 --mirror "" --subset $TCH/fit_r3.npy --teacher $TCH/train_tchSPEC_OOS.npy --init $INIT_GLA --epochs 4.0 --lr 4e-4 --w15 0.55,0.00,0.35,0.85 --eval_reg 3 --seed 96 --evals 1
  waitslot 1
  run_job OOS_G2_M_r2_s96 --cell $RG --layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 --kd 30 --kdreg 1.0,0.75,0.75,2.0 --odrop 0.03 --ema 0.98 --wd 0.01 --save_all_evals 0 --addvalid "" --vrep 0 --mirror exact --pmirror 0.5 --mirreg 1,2,3 --subset $TCH/fit_r2.npy --teacher $TCH/train_tchSPEC_OOS.npy --init $INIT_M --epochs 2.5 --lr 3e-4 --w15 0.55,0.00,0.35,0.85 --eval_reg 2 --seed 96 --evals 1
) &

(
  waitslot 2
  run_job OOS_G2_RG_r3_kd20_s97 --cell $RG --layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 --kd 20 --kdreg 1.0,0.75,0.75,2.0 --odrop 0.03 --ema 0.98 --wd 0.01 --save_all_evals 0 --addvalid "" --vrep 0 --mirror "" --subset $TCH/fit_r3.npy --teacher $TCH/train_tchSPEC_OOS.npy --init $INIT_RG --epochs 4.0 --lr 4e-4 --w15 0.55,0.00,0.35,0.85 --eval_reg 3 --seed 97 --evals 1
  waitslot 1
  run_job OOS_G2_GLA_r3_kd20_s197 --cell $GLA --layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 --kd 20 --kdreg 1.0,0.75,0.75,2.0 --odrop 0.03 --ema 0.98 --wd 0.01 --save_all_evals 0 --addvalid "" --vrep 0 --mirror "" --subset $TCH/fit_r3.npy --teacher $TCH/train_tchSPEC_OOS.npy --init $INIT_GLA --epochs 4.0 --lr 4e-4 --w15 0.55,0.00,0.35,0.85 --eval_reg 3 --seed 197 --evals 1
  waitslot 1
  run_job OOS_G2_GLA_r3_kd15_s300 --cell $GLA --layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 --kd 15 --kdreg 1.0,0.75,0.75,2.0 --odrop 0.03 --ema 0.98 --wd 0.01 --save_all_evals 0 --addvalid "" --vrep 0 --mirror "" --subset $TCH/fit_r3.npy --teacher $TCH/train_tchSPEC_OOS.npy --init $INIT_GLA --epochs 4.0 --lr 4e-4 --w15 0.55,0.00,0.35,0.85 --eval_reg 3 --seed 300 --evals 1
  waitslot 1
  run_job OOS_G2_M_r2_s97 --cell $RG --layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 --kd 30 --kdreg 1.0,0.75,0.75,2.0 --odrop 0.03 --ema 0.98 --wd 0.01 --save_all_evals 0 --addvalid "" --vrep 0 --mirror exact --pmirror 0.5 --mirreg 1,2,3 --subset $TCH/fit_r2.npy --teacher $TCH/train_tchSPEC_OOS.npy --init $INIT_M --epochs 2.5 --lr 3e-4 --w15 0.55,0.00,0.35,0.85 --eval_reg 2 --seed 97 --evals 1
) &

wait
st G2_STAGE2_DONE

# Stage 3: Soups + Inference
$PY agy_exp/soup_wlob5.py $RUNS/OOS_G2_RG_r3_kd20_soup2.pt $RUNS/OOS_G2_RG_r3_kd20_s96.pt $RUNS/OOS_G2_RG_r3_kd20_s97.pt >> "$LOGS/soups_main.log" 2>&1
$PY agy_exp/soup_wlob5.py $RUNS/OOS_G2_RG_r3_soup3.pt $RUNS/OOS_G2_RG_r3_kd20_s96.pt $RUNS/OOS_G2_RG_r3_kd20_s97.pt $RUNS/OOS_G2_RG_r3_kd12_s98.pt >> "$LOGS/soups_main.log" 2>&1
$PY agy_exp/soup_wlob5.py $RUNS/OOS_G2_GLA_r3_kd20_soup2.pt $RUNS/OOS_G2_GLA_r3_kd20_s197.pt $RUNS/OOS_G2_GLA_r3_kd20_s96.pt >> "$LOGS/soups_main.log" 2>&1
$PY agy_exp/soup_wlob5.py $RUNS/OOS_G2_GLA_r3_soup3.pt $RUNS/OOS_G2_GLA_r3_kd20_s197.pt $RUNS/OOS_G2_GLA_r3_kd20_s96.pt $RUNS/OOS_G2_GLA_r3_kd15_s300.pt >> "$LOGS/soups_main.log" 2>&1
$PY agy_exp/soup_wlob5.py $RUNS/OOS_G2_M_r2_soup2.pt $RUNS/OOS_G2_M_r2_s96.pt $RUNS/OOS_G2_M_r2_s97.pt >> "$LOGS/soups_main.log" 2>&1

$PY -u /dev/shm/agy_spec/infer_oos_spec.py --w15 0.55,0.00,0.35,0.85 \
  OOS_G2_RG_r3_kd20_s96=$RUNS/OOS_G2_RG_r3_kd20_s96.pt \
  OOS_G2_RG_r3_kd12_s98=$RUNS/OOS_G2_RG_r3_kd12_s98.pt \
  OOS_G2_RG_r3_kd20_soup2=$RUNS/OOS_G2_RG_r3_kd20_soup2.pt \
  OOS_G2_RG_r3_soup3=$RUNS/OOS_G2_RG_r3_soup3.pt \
  OOS_G2_GLA_r3_kd20_s197=$RUNS/OOS_G2_GLA_r3_kd20_s197.pt \
  OOS_G2_GLA_r3_kd15_s300=$RUNS/OOS_G2_GLA_r3_kd15_s300.pt \
  OOS_G2_GLA_r3_kd20_soup2=$RUNS/OOS_G2_GLA_r3_kd20_soup2.pt \
  OOS_G2_GLA_r3_soup3=$RUNS/OOS_G2_GLA_r3_soup3.pt \
  OOS_G2_M_r2_soup2=$RUNS/OOS_G2_M_r2_soup2.pt > "$LOGS/infer_main.log" 2>&1

st V5_OOS_MAIN_DONE
