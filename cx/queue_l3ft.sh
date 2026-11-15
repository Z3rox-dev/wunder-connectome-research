#!/bin/bash
# L3 window models (L3_s300/s400/s500) fine-tuned with NORMAL stateful training (full 20000-row sequences, chunk 1000) for 3 epochs at lr 2e-4.
# Judge V2 / holdout large tick vs the init model. Never stops any machine; never submits.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
F="--addvalid v1 --vrep 3 --cell mingru-H192 --layers 3 --hid 192 --bs 16 --chunk 1000 --epochs 3 --maskw data/train_pm.npy --teacher data/train_tch12.npy --unmix 1 --sside 48 --lr 0.0002 --kd 20 --kdreg 0.5,0.5,0.5,3 --wd 0.03 --hier 96 --dist 1.0 --mse 0.05 --compile 1 --evals 2"
runs=""
for s in 300 400 500; do python train.py --name L3FT_s$s $F --init runs/L3_s$s.pt --seed $s > logs/L3FT_s$s.log 2>&1 & runs="$runs L3FT_s$s"; sleep 90; done
wait
python eval_mix.py $runs > logs/l3ft_eval.log 2>&1; python plots/v2abs.py L3_s300 L3_s400 L3_s500 $runs > logs/l3ft_v2.log 2>&1; python plots/ens_both.py L3_s300,L3_s400,L3_s500 L3FT_s300,L3FT_s400,L3FT_s500 >> logs/l3ft_v2.log 2>&1
echo L3FT_DONE > logs/queue_l3ft.out
