#!/bin/bash
set -e
cd /workspace/cx
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NT=4
export CX_EVAL_BS=16
export CX_NOPIN=1
export CX_FASTSCAN=1
export CX_PREAD=1
export CX_NO_THP=1
export PYTHONPATH=/workspace/cx/agy_exp/pread_shim:/workspace/cx:${PYTHONPATH}
export GLIBC_TUNABLES="glibc.malloc.mmap_threshold=536870912:glibc.malloc.trim_threshold=2147483647:glibc.malloc.top_pad=536870912:glibc.malloc.arena_max=1"

PY=/workspace/cx_lit_dae_nov09_env/bin/python
OUT=/dev/shm/agy_ct5/runs
LOG=/dev/shm/agy_ct5/logs
OOF_DIR=/dev/shm/agy_ct5
FDIR=/workspace/cx/data/ct5_folds

mkdir -p "$OUT" "$LOG" "$OOF_DIR"
for k in 0 1 2 3; do
  [ -s "$FDIR/tr_comp_${k}.npy" ] || { echo "MISSING tr_comp_${k}.npy"; exit 1; }
  [ -s "$FDIR/tr_val_${k}.npy" ] || { echo "MISSING tr_val_${k}.npy"; exit 1; }
done

run_job() {
  local nm=$1; shift
  if grep -q "^DONE" "$LOG/${nm}.log" 2>/dev/null && [ -s "$OUT/${nm}.pt" ]; then
    echo "[SKIP] ${nm} already DONE"
    return 0
  fi
  echo "[START] ${nm} $(date -u +%FT%TZ)"
  "$@" > "$LOG/${nm}.log" 2>&1
  if grep -q "^DONE" "$LOG/${nm}.log" 2>/dev/null && [ -s "$OUT/${nm}.pt" ]; then
    echo "[DONE] ${nm} $(date -u +%FT%TZ)"
    return 0
  fi
  echo "[FAIL] ${nm} $(date -u +%FT%TZ)"
  return 1
}

MEM_COMMON="--layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 --odrop 0.06 --ema 0.995 --epochs 7.5 --wd 0.02 --kd 0 --mirror exact --pmirror 0.5 --mirreg 1,2,3 --vrep 1 --evals 1 --save_all_evals 0"

run_job OOF5G_f0 $PY -u agy_exp/train_wlob5.py --name OOF5G_f0 --outdir "$OUT" \
  --cell gla-H6-k8-d32-c1536-g60 $MEM_COMMON --addvalid v1 --subset "$FDIR/tr_comp_0.npy" --seed 197

run_job OOF5G_f1 $PY -u agy_exp/train_wlob5.py --name OOF5G_f1 --outdir "$OUT" \
  --cell gla-H6-k8-d32-c1536-g40 $MEM_COMMON --addvalid v1 --subset "$FDIR/tr_comp_1.npy" --seed 96

run_job OOF5G_f2 $PY -u agy_exp/train_wlob5.py --name OOF5G_f2 --outdir "$OUT" \
  --cell gla-H6-k8-d32-c1536-g60 $MEM_COMMON --addvalid v2 --subset "$FDIR/tr_comp_2.npy" --seed 300

run_job OOF5G_f3 $PY -u agy_exp/train_wlob5.py --name OOF5G_f3 --outdir "$OUT" \
  --cell gla-H6-k8-d32-c1536-g40 $MEM_COMMON --addvalid v2 --subset "$FDIR/tr_comp_3.npy" --seed 400

echo "[START] infer_oof5_gla $(date -u +%FT%TZ)"
$PY -u agy_exp/build_ct5_oof.py infer --arch gla --rundir "$OUT" --folddir "$FDIR" --outdir "$OOF_DIR" > "$LOG/infer_oof5_gla.log" 2>&1
grep -q "^INFER_CT5_OOF_DONE gla" "$LOG/infer_oof5_gla.log"

echo "=== CT5_OOF_S2_DONE $(date -u +%FT%TZ) ==="
