#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
cd /workspace/cx
PY=/venv/main/bin/python
TR=/workspace/cx/agy_exp/train_wlob5_spec.py
SOUP=/workspace/cx/agy_exp/soup_wlob5.py
OUT=/dev/shm/agy_day/prod7
LOG=/dev/shm/agy_day/logs
STAT="$LOG/prod2b_main.status"
SUB=/dev/shm/agy_spec/tch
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

# === Stage 1: r3 RG6 + GLA6 (5.5 ep, lr=0.0004, kd=500, kdreg=1,1,1,2) ===
RG_K="--kd 500.0 --kdreg 1.0,1.0,1.0,2.0 --eval_reg 3 --epochs 5.5 --subset $SUB/all_r3.npy --cell rglru-H192-k4-c1536-g80"
GLA_K="--kd 500.0 --kdreg 1.0,1.0,1.0,2.0 --eval_reg 3 --epochs 5.5 --subset $SUB/all_r3.npy --cell gla-H6-k8-d32-c1536-g60"

run_one 3 PROD7_RG6_r3_st1_s96  --seed 96  --lr 0.0004 --init "$OUT/PROD7_F_C6_s96.pt"  $RG_K &
P1=$!
run_one 3 PROD7_RG6_r3_st1_s197 --seed 197 --lr 0.0004 --init "$OUT/PROD7_F_C6_s96.pt"  $RG_K &
P2=$!
wait $P1 $P2

run_one 3 PROD7_RG6_r3_st1_s300 --seed 300 --lr 0.0004 --init "$OUT/PROD7_F_C6_s96.pt"  $RG_K &
P1=$!
run_one 3 PROD7_GLA6_r3_st1_s96 --seed 96  --lr 0.0004 --init "$OUT/PROD7_F_G6_s197.pt" $GLA_K &
P2=$!
wait $P1 $P2
do_soup3 "$OUT/PROD7_RG6_r3_st1_soup3.pt" "$OUT/PROD7_RG6_r3_st1_s96.pt" "$OUT/PROD7_RG6_r3_st1_s197.pt" "$OUT/PROD7_RG6_r3_st1_s300.pt"

run_one 3 PROD7_GLA6_r3_st1_s197 --seed 197 --lr 0.0004 --init "$OUT/PROD7_F_G6_s197.pt" $GLA_K &
P1=$!
run_one 3 PROD7_GLA6_r3_st1_s300 --seed 300 --lr 0.0004 --init "$OUT/PROD7_F_G6_s197.pt" $GLA_K &
P2=$!
wait $P1 $P2
do_soup3 "$OUT/PROD7_GLA6_r3_st1_soup3.pt" "$OUT/PROD7_GLA6_r3_st1_s96.pt" "$OUT/PROD7_GLA6_r3_st1_s197.pt" "$OUT/PROD7_GLA6_r3_st1_s300.pt"

# === Stage 2: r3 RG6 + GLA6 warm continuation (5.5 ep, lr=0.00035, kd=500) ===
run_one 3 PROD7_RG6_r3_s96  --seed 96  --lr 0.00035 --init "$OUT/PROD7_RG6_r3_st1_soup3.pt"  $RG_K &
P1=$!
run_one 3 PROD7_RG6_r3_s197 --seed 197 --lr 0.00035 --init "$OUT/PROD7_RG6_r3_st1_soup3.pt"  $RG_K &
P2=$!
wait $P1 $P2

run_one 3 PROD7_RG6_r3_s300 --seed 300 --lr 0.00035 --init "$OUT/PROD7_RG6_r3_st1_soup3.pt"  $RG_K &
P1=$!
run_one 3 PROD7_GLA6_r3_s96 --seed 96  --lr 0.00035 --init "$OUT/PROD7_GLA6_r3_st1_soup3.pt" $GLA_K &
P2=$!
wait $P1 $P2
do_soup3 "$OUT/PROD7_RG6_r3_soup3.pt" "$OUT/PROD7_RG6_r3_s96.pt" "$OUT/PROD7_RG6_r3_s197.pt" "$OUT/PROD7_RG6_r3_s300.pt"
rm -f "$OUT/PROD7_RG6_r3_st1_soup3.pt"

run_one 3 PROD7_GLA6_r3_s197 --seed 197 --lr 0.00035 --init "$OUT/PROD7_GLA6_r3_st1_soup3.pt" $GLA_K &
P1=$!
run_one 3 PROD7_GLA6_r3_s300 --seed 300 --lr 0.00035 --init "$OUT/PROD7_GLA6_r3_st1_soup3.pt" $GLA_K &
P2=$!
wait $P1 $P2
do_soup3 "$OUT/PROD7_GLA6_r3_soup3.pt" "$OUT/PROD7_GLA6_r3_s96.pt" "$OUT/PROD7_GLA6_r3_s197.pt" "$OUT/PROD7_GLA6_r3_s300.pt"
rm -f "$OUT/PROD7_GLA6_r3_st1_soup3.pt"

# === Stage 1: r1 MC4 (g80 mirrored) + C4 (g60 unmirrored!) ===
MC4_K="--kd 500.0 --kdreg 1.0,1.0,1.0,2.0 --eval_reg 1 --epochs 5.0 --subset $SUB/all_r1.npy --cell rglru-H192-k4-c1536-g80 --mirror exact --pmirror 0.5 --mirreg 1,2,3"
C4_K="--kd 500.0 --kdreg 1.0,1.0,1.0,2.0 --eval_reg 1 --epochs 5.0 --subset $SUB/all_r1.npy --cell rglru-H192-k4-c1536-g60"

run_one 1 PROD7_MC4_r1_st1_s96  --seed 96  --lr 0.0004 --init "$OUT/PROD7_F_MC4_s96.pt"  $MC4_K &
P1=$!
run_one 1 PROD7_MC4_r1_st1_s197 --seed 197 --lr 0.0004 --init "$OUT/PROD7_F_MC4_s96.pt"  $MC4_K &
P2=$!
wait $P1 $P2

run_one 1 PROD7_MC4_r1_st1_s300 --seed 300 --lr 0.0004 --init "$OUT/PROD7_F_MC4_s96.pt"  $MC4_K &
P1=$!
run_one 1 PROD7_C4_r1_st1_s96   --seed 96  --lr 0.0004 --init "$OUT/PROD7_F_C4_s300.pt" $C4_K &
P2=$!
wait $P1 $P2
do_soup3 "$OUT/PROD7_MC4_r1_st1_soup3.pt" "$OUT/PROD7_MC4_r1_st1_s96.pt" "$OUT/PROD7_MC4_r1_st1_s197.pt" "$OUT/PROD7_MC4_r1_st1_s300.pt"

run_one 1 PROD7_C4_r1_st1_s197  --seed 197 --lr 0.0004 --init "$OUT/PROD7_F_C4_s300.pt" $C4_K &
P1=$!
run_one 1 PROD7_C4_r1_st1_s300  --seed 300 --lr 0.0004 --init "$OUT/PROD7_F_C4_s300.pt" $C4_K &
P2=$!
wait $P1 $P2
do_soup3 "$OUT/PROD7_C4_r1_st1_soup3.pt" "$OUT/PROD7_C4_r1_st1_s96.pt" "$OUT/PROD7_C4_r1_st1_s197.pt" "$OUT/PROD7_C4_r1_st1_s300.pt"

# === Stage 2: r1 MC4 + C4, cross-paired into r0 C6 Stage 1 & Stage 2 ===
C6_K="--kd 500.0 --kdreg 1.0,1.0,1.0,2.0 --eval_reg 0 --epochs 6.0 --subset $SUB/all_r0.npy --cell rglru-H192-k4-c1536-g80"

run_one 1 PROD7_MC4_r1_s96  --seed 96  --lr 0.00035 --init "$OUT/PROD7_MC4_r1_st1_soup3.pt" $MC4_K &
P1=$!
run_one 1 PROD7_MC4_r1_s197 --seed 197 --lr 0.00035 --init "$OUT/PROD7_MC4_r1_st1_soup3.pt" $MC4_K &
P2=$!
wait $P1 $P2

run_one 1 PROD7_MC4_r1_s300 --seed 300 --lr 0.00035 --init "$OUT/PROD7_MC4_r1_st1_soup3.pt" $MC4_K &
P1=$!
run_one 1 PROD7_C4_r1_s96   --seed 96  --lr 0.00035 --init "$OUT/PROD7_C4_r1_st1_soup3.pt"  $C4_K &
P2=$!
wait $P1 $P2
do_soup3 "$OUT/PROD7_MC4_r1_soup3.pt" "$OUT/PROD7_MC4_r1_s96.pt" "$OUT/PROD7_MC4_r1_s197.pt" "$OUT/PROD7_MC4_r1_s300.pt"
rm -f "$OUT/PROD7_MC4_r1_st1_soup3.pt"

run_one 1 PROD7_C4_r1_s197  --seed 197 --lr 0.00035 --init "$OUT/PROD7_C4_r1_st1_soup3.pt"  $C4_K &
P1=$!
run_one 1 PROD7_C4_r1_s300  --seed 300 --lr 0.00035 --init "$OUT/PROD7_C4_r1_st1_soup3.pt"  $C4_K &
P2=$!
wait $P1 $P2
do_soup3 "$OUT/PROD7_C4_r1_soup3.pt" "$OUT/PROD7_C4_r1_s96.pt" "$OUT/PROD7_C4_r1_s197.pt" "$OUT/PROD7_C4_r1_s300.pt"
rm -f "$OUT/PROD7_C4_r1_st1_soup3.pt"

# r0 C6 Stage 1 + Stage 2
run_one 0 PROD7_C6_r0_st1_s96  --seed 96  --lr 0.0004 --init "$OUT/PROD7_F_C6_s96.pt" $C6_K &
P1=$!
run_one 0 PROD7_C6_r0_st1_s197 --seed 197 --lr 0.0004 --init "$OUT/PROD7_F_C6_s96.pt" $C6_K &
P2=$!
wait $P1 $P2
run_one 0 PROD7_C6_r0_st1_s300 --seed 300 --lr 0.0004 --init "$OUT/PROD7_F_C6_s96.pt" $C6_K
do_soup3 "$OUT/PROD7_C6_r0_st1_soup3.pt" "$OUT/PROD7_C6_r0_st1_s96.pt" "$OUT/PROD7_C6_r0_st1_s197.pt" "$OUT/PROD7_C6_r0_st1_s300.pt"

run_one 0 PROD7_C6_r0_s96  --seed 96  --lr 0.00035 --init "$OUT/PROD7_C6_r0_st1_soup3.pt" $C6_K &
P1=$!
run_one 0 PROD7_C6_r0_s197 --seed 197 --lr 0.00035 --init "$OUT/PROD7_C6_r0_st1_soup3.pt" $C6_K &
P2=$!
wait $P1 $P2
run_one 0 PROD7_C6_r0_s300 --seed 300 --lr 0.00035 --init "$OUT/PROD7_C6_r0_st1_soup3.pt" $C6_K
do_soup3 "$OUT/PROD7_C6_r0_soup3.pt" "$OUT/PROD7_C6_r0_s96.pt" "$OUT/PROD7_C6_r0_s197.pt" "$OUT/PROD7_C6_r0_s300.pt"
rm -f "$OUT/PROD7_C6_r0_st1_soup3.pt"

echo "[$(date -u +%H:%M:%S)] ALL DONE" >> "$STAT"
ls -lh "$OUT"/PROD7_*_soup3.pt
