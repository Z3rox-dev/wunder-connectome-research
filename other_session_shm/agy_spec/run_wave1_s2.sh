#!/bin/bash
set -e
cd /workspace/cx
PY=/workspace/cx_lit_dae_nov09_env/bin/python
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 CX_EVAL_BS=16 CX_NOPIN=1 CX_FASTSCAN=1
export TMPDIR=/dev/shm/agy_spec/tmp
RUNS=/dev/shm/agy_spec/runs
LOGS=/dev/shm/agy_spec/logs
TCH=/dev/shm/agy_spec/tch
SLOG=$LOGS/wave1_s2.log
st() { echo "$1 $(date -u +%FT%TZ)" >> $SLOG; }

RG=rglru-H192-k4-c1536-g80
W5="--layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 --kd 30 --kdreg 1.0,0.75,0.75,2.0 --odrop 0.03 --ema 0.98 --wd 0.01 --save_all_evals 0"

ntr() { ps -eo args | grep -E "agy_exp/train_wlob5_spec\.py --name" | grep -v grep | wc -l; }
waitslot() { sleep $1; while [ "$(ntr)" -ge 3 ]; do sleep 8; done; }

ftm() {
  n=$1; init=$2; reg=$3; sub=$4; ep=$5; lr=$6; seed=$7; mflg=$8
  if [ "$mflg" = "MIR" ]; then
    $PY -u agy_exp/train_wlob5_spec.py --name $n --outdir $RUNS --cell $RG $W5 \
      --addvalid "" --vrep 0 --mirror exact --pmirror 0.5 --mirreg 1,2,3 --subset $sub --teacher $TCH/train_tchCT6F.npy \
      --init $init --seed $seed --epochs $ep --lr $lr --evals 1 --eval_reg $reg \
      --w15 0.55,0.00,0.35,0.85 --aux_kd 0.0 > $LOGS/$n.log 2>&1
  else
    $PY -u agy_exp/train_wlob5_spec.py --name $n --outdir $RUNS --cell $RG $W5 \
      --addvalid "" --vrep 0 --mirror "" --subset $sub --teacher $TCH/train_tchCT6F.npy \
      --init $init --seed $seed --epochs $ep --lr $lr --evals 1 --eval_reg $reg \
      --w15 0.55,0.00,0.35,0.85 --aux_kd 0.0 > $LOGS/$n.log 2>&1
  fi
  if grep -q "^DONE" $LOGS/$n.log && [ -s $RUNS/$n.pt ]; then st "OK $n"; else st "FAIL $n"; fi
}

st W1_S2_START
( waitslot 1; ftm AGY_SPC4M_r2_w35_s96 $RUNS/STW5CT4MN_s96.pt 2 $TCH/fit_r2.npy 2.0 2e-4 96 MIR ) &
( waitslot 5; ftm AGY_SPC4M_r2_w35_s97 $RUNS/STW5CT4MN_s96.pt 2 $TCH/fit_r2.npy 2.0 2e-4 97 MIR ) &
( waitslot 9; ftm AGY_SPC4M_r2_w35_s98 $RUNS/STW5CT4MN_s96.pt 2 $TCH/fit_r2.npy 2.0 2e-4 98 MIR ) &
( waitslot 14; ftm AGY_SPC4_s197_r2_w35_s197 $RUNS/STW5CT4N_s197.pt 2 $TCH/fit_r2.npy 2.0 2e-4 197 UNM ) &
( waitslot 18; ftm AGY_SPC4_s197_r2_w35_s96 $RUNS/STW5CT4N_s197.pt 2 $TCH/fit_r2.npy 2.0 2e-4 96 UNM ) &
( waitslot 22; ftm AGY_SPC4_s197_r2_w35_s300 $RUNS/STW5CT4N_s197.pt 2 $TCH/fit_r2.npy 2.0 2e-4 300 UNM ) &
( waitslot 26; ftm AGY_SPC4M_r1_w0_s96 $RUNS/STW5CT4MN_s96.pt 1 $TCH/fit_r1.npy 3.0 2e-4 96 MIR ) &
( waitslot 30; ftm AGY_SPC4M_r1_w0_s97 $RUNS/STW5CT4MN_s96.pt 1 $TCH/fit_r1.npy 3.0 2e-4 97 MIR ) &
( waitslot 34; ftm AGY_SPC4M_r1_w0_s98 $RUNS/STW5CT4MN_s96.pt 1 $TCH/fit_r1.npy 3.0 2e-4 98 MIR ) &
( waitslot 38; ftm AGY_SPC4_s197_r1_w0_s197 $RUNS/STW5CT4N_s197.pt 1 $TCH/fit_r1.npy 3.0 2e-4 197 UNM ) &
( waitslot 42; ftm AGY_SPC4_s197_r1_w0_s96 $RUNS/STW5CT4N_s197.pt 1 $TCH/fit_r1.npy 3.0 2e-4 96 UNM ) &
( waitslot 46; ftm AGY_SPC4_s197_r1_w0_s300 $RUNS/STW5CT4N_s197.pt 1 $TCH/fit_r1.npy 3.0 2e-4 300 UNM ) &
( waitslot 50; ftm AGY_SPC4_s197_r0_w55_s197 $RUNS/STW5CT4N_s197.pt 0 $TCH/fit_r0.npy 3.0 2e-4 197 UNM ) &
( waitslot 54; ftm AGY_SPC4_s197_r0_w55_s96 $RUNS/STW5CT4N_s197.pt 0 $TCH/fit_r0.npy 3.0 2e-4 96 UNM ) &
( waitslot 58; ftm AGY_SPC4_s197_r0_w55_s300 $RUNS/STW5CT4N_s197.pt 0 $TCH/fit_r0.npy 3.0 2e-4 300 UNM ) &
wait

$PY agy_exp/soup_wlob5.py $RUNS/AGY_SPC4M_r2_w35_soup3.pt $RUNS/AGY_SPC4M_r2_w35_s96.pt $RUNS/AGY_SPC4M_r2_w35_s97.pt $RUNS/AGY_SPC4M_r2_w35_s98.pt >> $SLOG 2>&1
$PY agy_exp/soup_wlob5.py $RUNS/AGY_SPC4_s197_r2_w35_soup3.pt $RUNS/AGY_SPC4_s197_r2_w35_s197.pt $RUNS/AGY_SPC4_s197_r2_w35_s96.pt $RUNS/AGY_SPC4_s197_r2_w35_s300.pt >> $SLOG 2>&1
$PY agy_exp/soup_wlob5.py $RUNS/AGY_SPC4M_r1_w0_soup3.pt $RUNS/AGY_SPC4M_r1_w0_s96.pt $RUNS/AGY_SPC4M_r1_w0_s97.pt $RUNS/AGY_SPC4M_r1_w0_s98.pt >> $SLOG 2>&1
$PY agy_exp/soup_wlob5.py $RUNS/AGY_SPC4_s197_r1_w0_soup3.pt $RUNS/AGY_SPC4_s197_r1_w0_s197.pt $RUNS/AGY_SPC4_s197_r1_w0_s96.pt $RUNS/AGY_SPC4_s197_r1_w0_s300.pt >> $SLOG 2>&1
$PY agy_exp/soup_wlob5.py $RUNS/AGY_SPC4_s197_r0_w55_soup3.pt $RUNS/AGY_SPC4_s197_r0_w55_s197.pt $RUNS/AGY_SPC4_s197_r0_w55_s96.pt $RUNS/AGY_SPC4_s197_r0_w55_s300.pt >> $SLOG 2>&1
st W1_S2_DONE
