#!/bin/bash
# Model soup of A13: 3 low-LR fine-tunes (3 ep, different seeds) from MG8_d192L2_e14_last, weights averaged. Never stops the machine.
cd /workspace/cx; source /venv/main/bin/activate
gfree() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits; }
waitfree() { while true; do a=$(gfree); sleep 30; b=$(gfree); [ $a -gt $1 ] && [ $b -gt $1 ] && break; sleep 60; done; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
FT="--init runs/MG8_d192L2_e14_last.pt --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 4 --lr 0.001 --maskw data/train_pm.npy --teacher data/train_tch8.npy --kd 30 --dist 1.0"
for s in 131 132 133; do waitfree 7000; python train.py --name SG_$s --seed $s $FT > logs/SG_$s.log 2>&1 & sleep 300; done
wait
python soup.py SOUP2_A13 runs/SG_131_last.pt runs/SG_132_last.pt runs/SG_133_last.pt > logs/soup2.log 2>&1
python eval_mix.py SOUP2_A13 SG_131_last SG_132_last SG_133_last MG8_d192L2_e14_last MG8_d192L2_e14 > logs/soup2_eval.log 2>&1; echo SOUP2_DONE
