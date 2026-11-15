#!/bin/bash
# RB label members in the PRODUCTION-PROXY recipe (support-4): LE8F recipe (100% train + V1 x3, kd 0, 8 ep) with Rao-Blackwellised targets
# also on the V1 sequences (valid_rb5 from the train-only lookahead models = out-of-sample), rba .5, seeds 96/197 vs LE8F_s96/s197
# (V2 .6895/.6889; 4-member LE8F ensemble .6916). --graph 1 (CUDA graphs). Never stops machines; never submits.
export CX_NOPIN=1 CX_FASTSCAN=1
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
[ -s data/valid_rb5.npy ] || python rb_predict_valid.py 5 5 RB5_f0 RB5_f1 > logs/rb_predict_valid5.log 2>&1
[ -s data/valid_rb5.npy ] || { echo RBF_FAIL >> logs/queue_lab.out; exit 1; }
./queue_lab.sh RBF05 0 "--epochs 8 --rblab data/train_rb5.npy --rba 0.5 --graph 1" 96 &
sleep 90
./queue_lab.sh RBF05 0 "--epochs 8 --rblab data/train_rb5.npy --rba 0.5 --graph 1" 197 &
wait
echo RBF_DONE >> logs/queue_lab.out
