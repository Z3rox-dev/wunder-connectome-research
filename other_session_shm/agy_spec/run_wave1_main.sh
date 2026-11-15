#!/bin/bash
set -e
cd /workspace/cx
PY=/venv/main/bin/python
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 CX_EVAL_BS=16 CX_NOPIN=1 CX_FASTSCAN=1
export TMPDIR=/dev/shm/agy_spec/tmp
RUNS=/dev/shm/agy_spec/runs
LOGS=/dev/shm/agy_spec/logs
TCH=/dev/shm/agy_spec/tch
R1C=/dev/shm/agy_spec/r1_cks
SLOG=$LOGS/wave1_main.log
st() { echo "$1 $(date -u +%FT%TZ)" >> $SLOG; }

RG=rglru-H192-k4-c1536-g80
GLA=gla-H6-k8-d32-c1536-g60
W5="--layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 --kd 30 --kdreg 1.0,0.75,0.75,2.0 --odrop 0.03 --ema 0.98 --wd 0.01 --save_all_evals 0"

ntr() { ps -eo args | grep -E "^/venv/main/bin/python (-u )?agy_exp/train_wlob5_spec\.py --name" | grep -v grep | wc -l; }
waitslot() { sleep $1; while [ "$(ntr)" -ge 3 ]; do sleep 10; done; }

ft() {
  n=$1; init=$2; cell=$3; sub=$4; ep=$5; lr=$6; seed=$7; akd=$8
  $PY -u agy_exp/train_wlob5_spec.py --name $n --outdir $RUNS --cell $cell $W5 \
    --addvalid "" --vrep 0 --mirror "" --subset $sub --teacher $TCH/train_tchCT6F.npy \
    --init $init --seed $seed --epochs $ep --lr $lr --evals 1 --eval_reg 3 \
    --w15 0.55,0.00,0.35,0.85 --aux_kd $akd > $LOGS/$n.log 2>&1
  if grep -q "^DONE" $LOGS/$n.log && [ -s $RUNS/$n.pt ]; then st "OK $n"; else st "FAIL $n"; fi
}

st W1_MAIN_START
( waitslot 1; ft AGY_SPC6_r3_w85_s96 /workspace/cx/agy_exp/runs/STW5C6N_s96.pt $RG $TCH/fit_r3.npy 4.0 4e-4 96 0.0 ) &
( waitslot 8; ft AGY_SPC6_r3_w85_s97 /workspace/cx/agy_exp/runs/STW5C6N_s96.pt $RG $TCH/fit_r3.npy 4.0 4e-4 97 0.0 ) &
( waitslot 15; ft AGY_SPC6_r3_w85_s98 /workspace/cx/agy_exp/runs/STW5C6N_s96.pt $RG $TCH/fit_r3.npy 4.0 4e-4 98 0.0 ) &
( waitslot 25; ft AGY_SPG4_r3_w85_s197 /workspace/cx/agy_exp/runs/STW5GCT4N_s197.pt $GLA $TCH/fit_r3.npy 4.0 4e-4 197 0.0 ) &
( waitslot 30; ft AGY_SPG4_r3_w85_s96 /workspace/cx/agy_exp/runs/STW5GCT4N_s197.pt $GLA $TCH/fit_r3.npy 4.0 4e-4 96 0.0 ) &
( waitslot 35; ft AGY_SPG4_r3_w85_s300 /workspace/cx/agy_exp/runs/STW5GCT4N_s197.pt $GLA $TCH/fit_r3.npy 4.0 4e-4 300 0.0 ) &
( waitslot 40; ft AGY_SPC6_r3_w85_akd_s96 /workspace/cx/agy_exp/runs/STW5C6N_s96.pt $RG $TCH/fit_r3.npy 4.0 4e-4 96 0.20 ) &
( waitslot 45; ft AGY_SPC4_s197_r3_w85 /workspace/cx/agy_exp/runs/STW5CT4N_s197.pt $RG $TCH/fit_r3.npy 4.0 4e-4 197 0.0 ) &
wait

$PY agy_exp/soup_wlob5.py $RUNS/AGY_SPC6_r3_w85_soup3.pt $RUNS/AGY_SPC6_r3_w85_s96.pt $RUNS/AGY_SPC6_r3_w85_s97.pt $RUNS/AGY_SPC6_r3_w85_s98.pt >> $SLOG 2>&1
$PY agy_exp/soup_wlob5.py $RUNS/AGY_SPG4_r3_w85_soup3.pt $RUNS/AGY_SPG4_r3_w85_s197.pt $RUNS/AGY_SPG4_r3_w85_s96.pt $RUNS/AGY_SPG4_r3_w85_s300.pt >> $SLOG 2>&1

INF_ARGS=""
for p in SPC4_r0 SPC4M_r1 SPC4_r1 SPC4M_r2 SPC6_r3b SPG4_r3b SPC6_r3b_s97 SPC6_r3c; do
  [ -s "$R1C/$p.pt" ] && INF_ARGS="$INF_ARGS R1_$p=$R1C/$p.pt"
done
$PY -u /dev/shm/agy_spec/infer_oos_spec.py --w15 0.55,0.00,0.35,0.85 $INF_ARGS >> $SLOG 2>&1

$PY -u /dev/shm/agy_spec/infer_oos_spec.py \
  AGY_SPC6_r3_w85_s96=$RUNS/AGY_SPC6_r3_w85_s96.pt \
  AGY_SPC6_r3_w85_soup3=$RUNS/AGY_SPC6_r3_w85_soup3.pt \
  AGY_SPG4_r3_w85_s197=$RUNS/AGY_SPG4_r3_w85_s197.pt \
  AGY_SPG4_r3_w85_soup3=$RUNS/AGY_SPG4_r3_w85_soup3.pt \
  AGY_SPC6_r3_w85_akd_s96=$RUNS/AGY_SPC6_r3_w85_akd_s96.pt \
  AGY_SPC4_s197_r3_w85=$RUNS/AGY_SPC4_s197_r3_w85.pt >> $SLOG 2>&1
st W1_MAIN_DONE
