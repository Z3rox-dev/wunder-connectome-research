#!/bin/bash
# Fallback so the SUPPORT GPU never idles overnight: after T12_DONE, if no train.py starts within 20 min, run SE64_s197 + SE64_s300 (cheapest encoder, more seeds). Never stops the machine.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q T12_DONE logs/queue_t12s.out 2>/dev/null; do sleep 300; done
sleep 1200
if [ "$(ps -o args -C python | grep -c 'train.py --name')" -ge 1 ]; then echo "support busy, fallback skipped"; exit 0; fi
B="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tch10.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --senc 64"
python train.py --name SE64_s197 $B --seed 197 > logs/SE64_s197.log 2>&1 &
sleep 120; python train.py --name SE64_s300 $B --seed 300 > logs/SE64_s300.log 2>&1 &
wait; echo FBS_DONE
