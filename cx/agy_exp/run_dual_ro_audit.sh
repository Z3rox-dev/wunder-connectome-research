#!/bin/bash
set -e
cd /workspace/cx
PY=/venv/main/bin/python
RUNS=/workspace/cx/agy_exp/runs
TMP=/dev/shm/agy_runs
LOG=/workspace/cx/agy_exp/logs/dual_ro_audit.log

mkdir -p "$TMP" /dev/shm/pred_hold /dev/shm/pred_v2
[ -s "$TMP/STW5N_s96.pt" ] || cat << 'EOF' | bash
ssh -p 39559 root@154.68.174.226 'cat /workspace/cx/runs_x/STW5N_s96.pt' > /dev/shm/agy_runs/STW5N_s96.pt.tmp
mv /dev/shm/agy_runs/STW5N_s96.pt.tmp /dev/shm/agy_runs/STW5N_s96.pt
EOF

$PY agy_exp/patch_ro.py "$RUNS/STW5CT4N_s96.pt" "$TMP/STW5CT4N_s96_ro105.pt" W:0=0.55 W:1=0.45 W:2=0.0 W:3=0.40
$PY agy_exp/patch_ro.py "$RUNS/STW5CT4N_s96.pt" "$TMP/STW5CT4N_s96_roz012.pt" W:0=0.0 W:1=0.0 W:2=0.0 W:3=0.40
$PY agy_exp/patch_ro.py "$RUNS/STW5CT4N_s96.pt" "$TMP/STW5CT4N_s96_roz012_65.pt" W:0=0.0 W:1=0.0 W:2=0.0 W:3=0.65

$PY agy_exp/patch_ro.py "$RUNS/STW5GCT4N_s197.pt" "$TMP/STW5GCT4N_s197_ro105.pt" W:0=0.55 W:1=0.45 W:2=0.0 W:3=0.40
$PY agy_exp/patch_ro.py "$RUNS/STW5GCT4N_s197.pt" "$TMP/STW5GCT4N_s197_roz012_65.pt" W:0=0.0 W:1=0.0 W:2=0.0 W:3=0.65

$PY -u agy_exp/infer_dual_agy.py \
  STW5N_s96="$TMP/STW5N_s96.pt" \
  STW5CT4N_s96="$RUNS/STW5CT4N_s96.pt" \
  STW5CT4N_s96_ro105="$TMP/STW5CT4N_s96_ro105.pt" \
  STW5CT4N_s96_roz012="$TMP/STW5CT4N_s96_roz012.pt" \
  STW5CT4N_s96_roz012_65="$TMP/STW5CT4N_s96_roz012_65.pt" \
  STW5CT4N_s96_ro="$RUNS/STW5CT4N_s96_ro.pt" \
  STW5GCT4N_s197="$RUNS/STW5GCT4N_s197.pt" \
  STW5GCT4N_s197_ro105="$TMP/STW5GCT4N_s197_ro105.pt" \
  STW5GCT4N_s197_roz012_65="$TMP/STW5GCT4N_s197_roz012_65.pt" \
  STW5GCT4N_s197_ro="$RUNS/STW5GCT4N_s197_ro.pt"

{
  echo "=== SINGLE RG READOUT SWEEP (base = STW5N_s96) ==="
  bash agy_exp/eval_two_agy.sh STW5N_s96 \
    STW5CT4N_s96 STW5CT4N_s96_ro105 STW5CT4N_s96_roz012 STW5CT4N_s96_roz012_65 STW5CT4N_s96_ro

  echo ""
  echo "=== PAIR 0.55 RG + 0.45 GLA READOUT SWEEP (base = STW5CT4N_s96_ro105 + GLA_ro105) ==="
  bash agy_exp/eval_two_agy.sh \
    P_RO105=STW5CT4N_s96_ro105:0.55+STW5GCT4N_s197_ro105:0.45 \
    STW5N_s96 \
    P_BASE=STW5CT4N_s96:0.55+STW5GCT4N_s197:0.45 \
    P_Z012_40=STW5CT4N_s96_roz012:0.55+STW5GCT4N_s197_ro105:0.45 \
    P_Z012_65=STW5CT4N_s96_roz012_65:0.55+STW5GCT4N_s197_roz012_65:0.45 \
    P_Z012_85=STW5CT4N_s96_ro:0.55+STW5GCT4N_s197_ro:0.45 \
    P_RG105_G85=STW5CT4N_s96_ro105:0.55+STW5GCT4N_s197_ro:0.45
} > "$LOG" 2>&1

cat "$LOG"
rm -f "$TMP"/*.pt
rm -f /dev/shm/pred_v2/STW5CT4N_s96_roz012*.npy /dev/shm/pred_v2/STW5GCT4N_s197_roz012*.npy
rm -f /dev/shm/pred_hold/T_STW5CT4N_s96_roz012*.npy /dev/shm/pred_hold/T_STW5GCT4N_s197_roz012*.npy
echo "=== DUAL_RO_AUDIT_DONE ==="
