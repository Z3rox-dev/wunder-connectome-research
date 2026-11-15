#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
rm -f /dev/shm/agy_day/S2_PROD2B_DONE
cd /workspace/cx
PY=/workspace/cx_lit_dae_nov09_env/bin/python
TR=/workspace/cx/agy_exp/train_wlob5_spec.py
SOUP=/workspace/cx/agy_exp/soup_wlob5.py
OUT=/dev/shm/agy_day/prod7
LOG=/dev/shm/agy_day/logs
STAT="$LOG/prod2b_s2.status"
SUB=/dev/shm/agy_v5/tch
: > "$STAT"

COMMON="--outdir $OUT --addvalid all --vrep 2 --vrep_scale 1 --bs 16 --chunk 1000 --wd 0.01 --hz 5 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --odrop 0.03 --ema 0.98 --teacher /dev/shm/agy_day/tch/train_tchCT7XF.npy --evals 1"

run_one() {
  local vreg="$1" name="$2"; shift 2
  echo "[$(date -u +%H:%M:%S)] START $name" >> "$STAT"
  CX_VREG="$vreg" "$PY" -u "$TR" --name "$name" $COMMON "$@" > "$LOG/${name}.log" 2>&1
  echo "[$(date -u +%H:%M:%S)] DONE  $name (rc=$?)" >> "$STAT"
}

do_soup3() {
  local out="$1" s1="$2" s2="$3" s3="$4"
  local line
  line=$("$PY" -u "$SOUP" "$out" "$s1" "$s2" "$s3" 2>&1)
  echo "$line" >> "$STAT"
  "$PY" -c "import re, torch; m=re.search(r'max\|w0-w1\|=([0-9.]+)', '''$line'''); assert m and float(m.group(1)) > 0, '''$line'''; c0=torch.load('''$s1''',map_location='cpu',weights_only=False); c2=torch.load('''$s3''',map_location='cpu',weights_only=False); d=max(float((c0['sd'][k].float()-c2['sd'][k].float()).abs().max()) for k in c0['sd'] if torch.is_floating_point(c0['sd'][k])); assert d > 0, f's1==s3 {d}'"
  rm -f "$s1" "$s2" "$s3"
}

# === Stage 1: r3 GLA4 (5.5 ep) + RGM6 (5.0 ep mirrored) ===
GLA4_K="--kd 500.0 --kdreg 1.0,1.0,1.0,2.0 --eval_reg 3 --epochs 5.5 --subset $SUB/all_r3.npy --cell gla-H6-k8-d32-c1536-g60"
RGM6_K="--kd 500.0 --kdreg 1.0,1.0,1.0,2.0 --eval_reg 3 --epochs 5.0 --subset $SUB/all_r3.npy --cell rglru-H192-k4-c1536-g80 --mirror exact --pmirror 0.5 --mirreg 1,2,3"

run_one 3 PROD7_GLA4_r3_st1_s96  --seed 96  --lr 0.0004 --init "$OUT/PROD7_F_G4_s197.pt"  $GLA4_K &
P1=$!
run_one 3 PROD7_GLA4_r3_st1_s197 --seed 197 --lr 0.0004 --init "$OUT/PROD7_F_G4_s197.pt"  $GLA4_K &
P2=$!
wait $P1 $P2

run_one 3 PROD7_GLA4_r3_st1_s300 --seed 300 --lr 0.0004 --init "$OUT/PROD7_F_G4_s197.pt"  $GLA4_K &
P1=$!
run_one 3 PROD7_RGM6_r3_st1_s96  --seed 96  --lr 0.0004 --init "$OUT/PROD7_F_MC6_s197.pt" $RGM6_K &
P2=$!
wait $P1 $P2
do_soup3 "$OUT/PROD7_GLA4_r3_st1_soup3.pt" "$OUT/PROD7_GLA4_r3_st1_s96.pt" "$OUT/PROD7_GLA4_r3_st1_s197.pt" "$OUT/PROD7_GLA4_r3_st1_s300.pt"

run_one 3 PROD7_RGM6_r3_st1_s197 --seed 197 --lr 0.0004 --init "$OUT/PROD7_F_MC6_s197.pt" $RGM6_K &
P1=$!
run_one 3 PROD7_RGM6_r3_st1_s300 --seed 300 --lr 0.0004 --init "$OUT/PROD7_F_MC6_s197.pt" $RGM6_K &
P2=$!
wait $P1 $P2
do_soup3 "$OUT/PROD7_RGM6_r3_st1_soup3.pt" "$OUT/PROD7_RGM6_r3_st1_s96.pt" "$OUT/PROD7_RGM6_r3_st1_s197.pt" "$OUT/PROD7_RGM6_r3_st1_s300.pt"

# === Stage 2: r3 GLA4 + RGM6 warm continuation (lr=0.00035, kd=500) ===
run_one 3 PROD7_GLA4_r3_s96  --seed 96  --lr 0.00035 --init "$OUT/PROD7_GLA4_r3_st1_soup3.pt" $GLA4_K &
P1=$!
run_one 3 PROD7_GLA4_r3_s197 --seed 197 --lr 0.00035 --init "$OUT/PROD7_GLA4_r3_st1_soup3.pt" $GLA4_K &
P2=$!
wait $P1 $P2

run_one 3 PROD7_GLA4_r3_s300 --seed 300 --lr 0.00035 --init "$OUT/PROD7_GLA4_r3_st1_soup3.pt" $GLA4_K &
P1=$!
run_one 3 PROD7_RGM6_r3_s96  --seed 96  --lr 0.00035 --init "$OUT/PROD7_RGM6_r3_st1_soup3.pt" $RGM6_K &
P2=$!
wait $P1 $P2
do_soup3 "$OUT/PROD7_GLA4_r3_soup3.pt" "$OUT/PROD7_GLA4_r3_s96.pt" "$OUT/PROD7_GLA4_r3_s197.pt" "$OUT/PROD7_GLA4_r3_s300.pt"
rm -f "$OUT/PROD7_GLA4_r3_st1_soup3.pt"

run_one 3 PROD7_RGM6_r3_s197 --seed 197 --lr 0.00035 --init "$OUT/PROD7_RGM6_r3_st1_soup3.pt" $RGM6_K &
P1=$!
run_one 3 PROD7_RGM6_r3_s300 --seed 300 --lr 0.00035 --init "$OUT/PROD7_RGM6_r3_st1_soup3.pt" $RGM6_K &
P2=$!
wait $P1 $P2
do_soup3 "$OUT/PROD7_RGM6_r3_soup3.pt" "$OUT/PROD7_RGM6_r3_s96.pt" "$OUT/PROD7_RGM6_r3_s197.pt" "$OUT/PROD7_RGM6_r3_s300.pt"
rm -f "$OUT/PROD7_RGM6_r3_st1_soup3.pt"

# === r2 MC6 k60 (3.5 ep, lr=0.00035, kd=60, kdreg=1,1,1,1.5) ===
MC6R2_K="--kd 60.0 --kdreg 1.0,1.0,1.0,1.5 --eval_reg 2 --epochs 3.5 --lr 0.00035 --subset $SUB/all_r2.npy --init $OUT/PROD7_F_MC6_s197.pt --cell rglru-H192-k4-c1536-g80 --mirror exact --pmirror 0.5 --mirreg 1,2,3"
run_one 2 PROD7_MC6_r2_s96  --seed 96  $MC6R2_K &
P1=$!
run_one 2 PROD7_MC6_r2_s197 --seed 197 $MC6R2_K &
P2=$!
wait $P1 $P2
run_one 2 PROD7_MC6_r2_s300 --seed 300 $MC6R2_K
do_soup3 "$OUT/PROD7_MC6_r2_soup3.pt" "$OUT/PROD7_MC6_r2_s96.pt" "$OUT/PROD7_MC6_r2_s197.pt" "$OUT/PROD7_MC6_r2_s300.pt"

echo "[$(date -u +%H:%M:%S)] ALL DONE" >> "$STAT"
ls -lh "$OUT"/PROD7_*_soup3.pt
touch /dev/shm/agy_day/S2_PROD2B_DONE
