#!/bin/bash
set -e
cd /workspace/cx
PY=/workspace/cx_lit_dae_nov09_env/bin/python
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 CX_EVAL_BS=16 CX_NOPIN=1 CX_FASTSCAN=1
export TMPDIR=/dev/shm/agy_v5/tmp
mkdir -p "$TMPDIR" /dev/shm/agy_v5/{prod_runs,logs}
RUNS=/dev/shm/agy_v5/prod_runs
LOGS=/dev/shm/agy_v5/logs
TCH=/dev/shm/agy_v5/tch
CKS=/dev/shm/agy_cks
SLOG=$LOGS/prod_s2.status
st() { echo "$1 $(date -u +%FT%TZ)" >> "$SLOG"; }

RG=rglru-H192-k4-c1536-g80
RG60=rglru-H192-k4-c1536-g60
GLA=gla-H6-k8-d32-c1536-g60
MAX_JOBS=${MAX_JOBS:-3}

run_job() {
  local nm=$1; shift
  if [ -s "$RUNS/$nm.pt" ] && grep -q "^DONE" "$LOGS/$nm.log" 2>/dev/null; then
    st "SKIP $nm"
    return 0
  fi
  st "START $nm"
  if $PY -u agy_exp/train_wlob5_spec.py --name "$nm" --outdir "$RUNS" \
      --layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 \
      --hz 5 --hzt 4,16,64,256 --tdb 1.0 --kdreg 1.0,0.75,0.75,2.0 \
      --odrop 0.03 --ema 0.98 --wd 0.01 --save_all_evals 0 --addvalid "" --vrep 0 --evals 1 \
      "$@" > "$LOGS/$nm.log" 2>&1; then
    if grep -q "^DONE" "$LOGS/$nm.log" && [ -s "$RUNS/$nm.pt" ]; then
      st "OK $nm"
      return 0
    fi
  fi
  st "FAIL $nm"
  return 1
}

spawn_slot() {
  while [ "$(jobs -pr | wc -l)" -ge "$MAX_JOBS" ]; do
    sleep 5
  done
  run_job "$@" &
  sleep 2
}

st PROD_S2_START

# Group 5: PROD_SPC6_hz_r3 (3 seeds, PW5CT6_s96, train_tchCT6)
for s in 96 97 98; do
  spawn_slot "PROD_SPC6_hz_r3_s${s}" --cell $RG --subset $TCH/all_r3.npy --teacher $TCH/train_tchCT6.npy --init $CKS/PW5CT6_s96.pt --mirror "" --hzg 2.5 --hzm 1.5 --kd 12 --epochs 4.0 --lr 4e-4 --w15 0.35,0.00,0.18,0.68 --eval_reg 3 --seed $s
done

# Group 6: PROD_SPG6_hz_r3 (3 seeds, PW5GCT4_s197, train_tchCT6)
spawn_slot PROD_SPG6_hz_r3_s96  --cell $GLA --subset $TCH/all_r3.npy --teacher $TCH/train_tchCT6.npy --init $CKS/PW5GCT4_s197.pt --mirror "" --epochs 4.0 --lr 4e-4 --w15 0.32,0.00,0.18,0.72 --eval_reg 3 --hzg 2.5 --hzm 1.5 --kd 15 --seed 96
spawn_slot PROD_SPG6_hz_r3_s197 --cell $GLA --subset $TCH/all_r3.npy --teacher $TCH/train_tchCT6.npy --init $CKS/PW5GCT4_s197.pt --mirror "" --epochs 4.0 --lr 4e-4 --w15 0.32,0.00,0.18,0.72 --eval_reg 3 --hzg 1.0 --hzm 0.5 --kd 15 --seed 197
spawn_slot PROD_SPG6_hz_r3_s300 --cell $GLA --subset $TCH/all_r3.npy --teacher $TCH/train_tchCT6.npy --init $CKS/PW5GCT4_s197.pt --mirror "" --epochs 4.0 --lr 4e-4 --w15 0.32,0.00,0.18,0.72 --eval_reg 3 --hzg 1.5 --hzm 1.0 --kd 22 --seed 300

# Group 7: PROD_G1_M_r2 (3 seeds, PW5CT4MF_s96, train_tchCT6)
for s in 96 97 98; do
  spawn_slot "PROD_G1_M_r2_s${s}" --cell $RG --subset $TCH/all_r2.npy --teacher $TCH/train_tchCT6.npy --init $CKS/PW5CT4MF_s96.pt --mirror exact --pmirror 0.5 --mirreg 1,2,3 --hzg 1.0 --hzm 0.5 --kd 30 --epochs 2.5 --lr 2e-4 --w15 0.32,0.00,0.18,0.72 --eval_reg 2 --seed $s
done

# Group 8: PROD_C4u_r2 (3 seeds, PW5CT4_s300, g60, train_tchCT6)
for s in 96 197 300; do
  spawn_slot "PROD_C4u_r2_s${s}" --cell $RG60 --subset $TCH/all_r2.npy --teacher $TCH/train_tchCT6.npy --init $CKS/PW5CT4_s300.pt --mirror "" --hzg 1.0 --hzm 0.5 --kd 30 --epochs 2.5 --lr 2e-4 --w15 0.35,0.00,0.18,0.68 --eval_reg 2 --seed $s
done

# Group 9: PROD_C4u_r1 (3 seeds, PW5CT4_s300, g60, train_tchCT6)
for s in 96 197 300; do
  spawn_slot "PROD_C4u_r1_s${s}" --cell $RG60 --subset $TCH/all_r1.npy --teacher $TCH/train_tchCT6.npy --init $CKS/PW5CT4_s300.pt --mirror "" --hzg 1.0 --hzm 0.5 --kd 30 --epochs 3.0 --lr 2e-4 --w15 0.35,0.00,0.18,0.68 --eval_reg 1 --seed $s
done

# Group 10: PROD_C6_r0 (3 seeds, PW5CT6_s96, train_tchCT6)
for s in 96 97 98; do
  spawn_slot "PROD_C6_r0_s${s}" --cell $RG --subset $TCH/all_r0.npy --teacher $TCH/train_tchCT6.npy --init $CKS/PW5CT6_s96.pt --mirror "" --hzg 1.0 --hzm 0.5 --kd 30 --epochs 3.0 --lr 2e-4 --w15 0.32,0.00,0.18,0.72 --eval_reg 0 --seed $s
done

wait
st PROD_S2_TRAINS_DONE

for g in \
  PROD_SPC6_hz_r3_s96 PROD_SPC6_hz_r3_s97 PROD_SPC6_hz_r3_s98 \
  PROD_SPG6_hz_r3_s96 PROD_SPG6_hz_r3_s197 PROD_SPG6_hz_r3_s300 \
  PROD_G1_M_r2_s96 PROD_G1_M_r2_s97 PROD_G1_M_r2_s98 \
  PROD_C4u_r2_s96 PROD_C4u_r2_s197 PROD_C4u_r2_s300 \
  PROD_C4u_r1_s96 PROD_C4u_r1_s197 PROD_C4u_r1_s300 \
  PROD_C6_r0_s96 PROD_C6_r0_s97 PROD_C6_r0_s98; do
  grep -q "^DONE" "$LOGS/${g}.log" || { st "MISSING_DONE $g"; exit 1; }
  [ -s "$RUNS/${g}.pt" ] || { st "MISSING_PT $g"; exit 1; }
done

$PY agy_exp/soup_wlob5.py $RUNS/PROD_SPC6_hz_r3_soup3.pt $RUNS/PROD_SPC6_hz_r3_s96.pt $RUNS/PROD_SPC6_hz_r3_s97.pt $RUNS/PROD_SPC6_hz_r3_s98.pt >> "$LOGS/soups_prod_s2.log" 2>&1
$PY agy_exp/soup_wlob5.py $RUNS/PROD_SPG6_hz_r3_soup3.pt $RUNS/PROD_SPG6_hz_r3_s96.pt $RUNS/PROD_SPG6_hz_r3_s197.pt $RUNS/PROD_SPG6_hz_r3_s300.pt >> "$LOGS/soups_prod_s2.log" 2>&1
$PY agy_exp/soup_wlob5.py $RUNS/PROD_G1_M_r2_soup3.pt    $RUNS/PROD_G1_M_r2_s96.pt    $RUNS/PROD_G1_M_r2_s97.pt    $RUNS/PROD_G1_M_r2_s98.pt    >> "$LOGS/soups_prod_s2.log" 2>&1
$PY agy_exp/soup_wlob5.py $RUNS/PROD_C4u_r2_soup3.pt     $RUNS/PROD_C4u_r2_s96.pt     $RUNS/PROD_C4u_r2_s197.pt    $RUNS/PROD_C4u_r2_s300.pt    >> "$LOGS/soups_prod_s2.log" 2>&1
$PY agy_exp/soup_wlob5.py $RUNS/PROD_C4u_r1_soup3.pt     $RUNS/PROD_C4u_r1_s96.pt     $RUNS/PROD_C4u_r1_s197.pt    $RUNS/PROD_C4u_r1_s300.pt    >> "$LOGS/soups_prod_s2.log" 2>&1
$PY agy_exp/soup_wlob5.py $RUNS/PROD_C6_r0_soup3.pt      $RUNS/PROD_C6_r0_s96.pt      $RUNS/PROD_C6_r0_s97.pt      $RUNS/PROD_C6_r0_s98.pt      >> "$LOGS/soups_prod_s2.log" 2>&1

st PROD_S2_DONE
