#!/bin/bash
# PERIOD EMBEDDING test (label level, LE8F production recipe = train + V1 x3, 8 ep, kd 0): --period 1 (learned period vector on the recurrent input + head bias;
# train sequences flag 0, valid flag 1; V2 evaluated with flag 1 = recent and flag 0) vs graph-mode controls LE8G. Writes PERIOD_DONE / PERIOD_FAIL.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_NOPIN=1
K="--addvalid v1 --vrep 3 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 8 --maskw data/train_pm.npy --teacher data/train_tch12.npy --kd 0 --unmix 1 --sside 48 --lr 0.001 --kdreg 0.5,0.5,0.5,2 --hier 128 --dist 1.0 --compile 1 --evals 4 --nseq 0 --graph 1"
run() { python train.py --name $1 $K $2 --seed $3 > logs/$1.log 2>&1 || echo "$1 FAILED" >> logs/period.log; }
for p in "LE8P_s96:--period~1:96 LE8P_s197:--period~1:197" "LE8P_s300:--period~1:300 LE8G_s96::96" "LE8P_s400:--period~1:400 LE8G_s197::197"; do
  for j in $p; do IFS=: read n f s <<< "$j"; run $n "${f//\~/ }" $s & sleep 60; done; wait
done
for n in LE8P_s96 LE8P_s197 LE8P_s300 LE8P_s400 LE8G_s96 LE8G_s197; do [ -f runs/$n.pt ] || { echo PERIOD_FAIL >> logs/queue_lab.out; exit 1; }; done
python plots/period_eval.py LE8P_s96 LE8P_s197 LE8P_s300 LE8P_s400 >> logs/period.log 2>&1
python eval_mix.py LE8G_s96 LE8G_s197 > /dev/null 2>&1; python plots/v2abs.py LE8G_s96 LE8G_s197 >> logs/period.log 2>&1
python eval_mix.py LE8P_s96 LE8P_s197 LE8P_s300 LE8P_s400 >> logs/period.log 2>&1
echo PERIOD_DONE >> logs/queue_lab.out
