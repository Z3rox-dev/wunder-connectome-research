#!/bin/bash
# Fallback so the MAIN GPU never idles overnight: after SIAM_DONE, if no train.py starts within 20 min, run SE96_s400 + SE96_s500 (more cost-neutral encoder seeds for U21), then evaluate. Never stops any machine.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q SIAM_DONE logs/queue_lit10.out 2>/dev/null; do sleep 300; done
sleep 1200
if [ "$(ps -o args -C python | grep -c 'train.py --name')" -ge 1 ]; then echo "main busy, fallback skipped"; exit 0; fi
B="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tch10.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --senc 96"
python train.py --name SE96_s400 $B --seed 400 > logs/SE96_s400.log 2>&1 &
sleep 120; python train.py --name SE96_s500 $B --seed 500 > logs/SE96_s500.log 2>&1 &
wait
python eval_mix.py SE96_s400 SE96_s500 UT10_s400 UT10_s500 > logs/fbm_eval.log 2>&1; python paired_boot.py UT10_s400 SE96_s400 > logs/fbm_boot1.log 2>&1; python paired_boot.py UT10_s500 SE96_s500 > logs/fbm_boot2.log 2>&1; echo FBM_DONE
