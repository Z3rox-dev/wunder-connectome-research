#!/bin/bash
# BatchEnsemble students (cell mingru-H192-e$E): one shared-weight model with E members (rank-1 scales), eval = mean of members.
# Usage: job_be.sh TAG E "RECIPE FLAGS" SEED... (2 jobs per GPU). Marker BE_<TAG>_DONE / BE_<TAG>_FAIL in logs/queue_lab.out.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null || export PATH=/opt/conda/bin:$PATH; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1 CX_NOPIN=1
T=$1; E=$2; R=$3; shift 3
for s in "$@"; do python train.py --name ${T}_s$s $R --cell mingru-H192-e$E --seed $s > logs/${T}_s$s.log 2>&1 & sleep 60; done; wait
for s in "$@"; do [ -f runs/${T}_s${s}_last.pt ] || { echo BE_${T}_FAIL >> logs/queue_lab.out; exit 1; }; done
echo BE_${T}_DONE >> logs/queue_lab.out
