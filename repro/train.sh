#!/bin/bash
# Full training pipeline, raw competition data -> submission zip.   usage: bash repro/train.sh [STAGE]
#   STAGE (optional) resumes from a stage: 0 data | 1 members | 2 teachers | 3 students | 4 package | 5 evaluate
# Expects the repository at /workspace/repo (cx/ is linked to /workspace/cx, the path all scripts use) and the official
# starter pack in /workspace/wnn_connectome_starterpack (downloaded automatically if missing).
# Every stage is restartable: finished jobs are skipped.
set -euo pipefail
START=${1:-0}
REPO=/workspace/repo; PY=${PY:-/venv/main/bin/python}; LOG=/workspace/repro/logs; NGPU=${NGPU:-$(nvidia-smi -L | wc -l)}
export PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
mkdir -p $LOG /workspace/repro
ln -sfn $REPO/cx /workspace/cx
cd /workspace/cx
mkdir -p data runs runs_p runs_repro
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a $LOG/train.status; }

if [ "$START" -le 0 ]; then
  say "STAGE 0: data"
  if [ ! -s /workspace/wnn_connectome_starterpack/datasets/train.parquet ]; then
    curl -sSL --retry 5 https://files.wundernn.io/wnn_connectome_starterpack.tar.gz | tar -xz -C /workspace
  fi
  # parquet -> memmaps (features fp16; the competition used fp16 for valid too -> one-line change of cx/convert.py)
  [ -s data/train_x.npy ] || { sed "s/('valid', np.float32)/('valid', np.float16)/" convert.py > /workspace/repro/convert.py; $PY /workspace/repro/convert.py > $LOG/convert.log 2>&1; }
  $PY $REPO/repro/make_units.py                                      # per-sequence tick unit -> regime
  $PY -c "import numpy as np; np.save('data/subset_all.npy', np.arange(10607, dtype=np.int64))"
  [ -s data/train_pm.npy ] || CUDA_VISIBLE_DEVICES=0 $PY -u maskmodel.py > $LOG/maskmodel.log 2>&1   # causal mask model -> train row weights
  [ -s data/valid_pm_fromv2.npy ] || CUDA_VISIBLE_DEVICES=0 $PY -u maskmodel_v2.py > $LOG/maskmodel_v2.log 2>&1   # same model fitted on V2 -> valid row weights (minGRU F step)
  # linear spread estimate used by the minGRU readout (package key `sw`; rebuilt from data, identical to the shipped one)
  [ -s eda2/f4_prevedibilita/spread_w.npy ] || (cd eda2/f4_prevedibilita && $PY spread_lin.py > $LOG/spread_lin.log 2>&1)
  # decode tables: recovered exactly from the shipped package (see README "Decode tables"), mirror tables rebuilt from valid data
  [ -s runs/mirror_tabs_v4.pt ] || { $PY $REPO/cx/repro/recover_tables.py $REPO/packages/submission_RT125v6_ct7xf_r13tworoutes_soup3_fastkv6_int8.zip --ckpt $REPO/checkpoints/wl5_bases_archive/PW5CT6_s96.pt && bash $REPO/cx/repro/build_mirror_tabs.sh; }
  # bit-exact check against the fingerprints recorded during the competition
  $PY $REPO/repro/check_hashes.py data $REPO/cx/handoff/literature_nov09/remote_setup/dataset_equivalence.json \
      train_x.npy train_y.npy valid_x.npy valid_y.npy valid_m.npy train_unit.npy valid_unit.npy train_pm.npy | tee -a $LOG/train.status
fi
if [ "$START" -le 1 ]; then
  say "STAGE 1: label-only teacher members"
  $PY $REPO/repro/run_jobs.py $REPO/repro/jobs_stage1.py --ngpu $NGPU --per_gpu 4
fi
if [ "$START" -le 2 ]; then
  say "STAGE 2: teachers"
  $PY -u $REPO/repro/build_teachers.py all > $LOG/teachers.log 2>&1; grep -A12 "^CT2 " $LOG/teachers.log | tee -a $LOG/train.status || true
fi
if [ "$START" -le 3 ]; then
  say "STAGE 3-5: students (base, side-A minGRU, r3 train-route, Gen-7 specialists, soups)"
  $PY $REPO/repro/run_jobs.py $REPO/repro/jobs_students.py --ngpu $NGPU --per_gpu 3
fi
if [ "$START" -le 4 ]; then
  say "STAGE 6: package"
  CUDA_VISIBLE_DEVICES=0 $PY -u $REPO/repro/pack_rt125.py /workspace/repro/pkg > $LOG/pack.log 2>&1; tail -20 $LOG/pack.log | tee -a $LOG/train.status
fi
if [ "$START" -le 5 ]; then
  say "STAGE 7: local evaluation of the rebuilt package vs the shipped one (valid, official metric)"
  $PY -u $REPO/repro/eval_package.py /workspace/repro/pkg/submission_RT125v6_repro.zip \
      $REPO/packages/submission_RT125v6_ct7xf_r13tworoutes_soup3_fastkv6_int8.zip > $LOG/eval.log 2>&1; tail -20 $LOG/eval.log | tee -a $LOG/train.status
fi
say "DONE"
