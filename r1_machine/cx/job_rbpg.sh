#!/bin/bash
# PRODUCTION RB label members (speculative, pending the production-proxy check): LE8A recipe (kd 0, 8 ep, train + ALL valid x3) + Rao-Blackwellised
# targets (train: cross-fitted RB5 folds; valid: mean of the train-only RB5 models, out-of-sample), rba .5, --graph 1 --chunk 2000 (CUDA graphs = fast path, validated FV2;
# same as the 4-vs-4 test). Seeds given as args, 2 at a time. Never stops machines; never submits.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export CX_FASTSCAN=1 CX_NOPIN=1
[ -s data/valid_rb5.npy ] || python rb_predict_valid.py 5 5 RB5_f0 RB5_f1 > logs/rb_predict_valid5.log 2>&1
[ -s data/valid_rb5.npy ] || { echo RBP_FAIL >> logs/queue_lab.out; exit 1; }
set -- "$@"; while [ $# -gt 0 ]; do
  ./queue_lab.sh LE8RA 0 "--epochs 8 --addvalid all --rblab data/train_rb5.npy --rba 0.5 --graph 1 --chunk 2000" $1 &
  [ $# -gt 1 ] && { sleep 60; ./queue_lab.sh LE8RA 0 "--epochs 8 --addvalid all --rblab data/train_rb5.npy --rba 0.5 --graph 1 --chunk 2000" $2 & }
  wait; shift; [ $# -gt 0 ] && shift
done
echo RBP_DONE >> logs/queue_lab.out
