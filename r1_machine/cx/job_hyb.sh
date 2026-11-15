#!/bin/bash
# HYBRID label members (LE8F recipe, train + V1x3, 8 ep): HYB = LRU first + 2 minGRU (Mamba App. E.4 order), HYBR = reverse. Seed $2, name $1, spec $3.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1
N=$1; s=$2; SPEC=$3; T=${4:-data/train_tch10.npy}
L="--addvalid v1 --vrep 3 --cell $SPEC --layers 3 --hid 192 --bs 16 --chunk 1000 --epochs 8 --maskw data/train_pm.npy --teacher $T --kd 0 --unmix 1 --sside 48 --lr 0.001 --kdreg 0.5,0.5,0.5,2 --hier 128 --dist 1.0 --compile 0 --evals 4 --nseq 0 --graph 1"
python train.py --name ${N}_s$s $L --seed $s > logs/${N}_s$s.log 2>&1 && echo ${N}_DONE_s$s >> logs/queue_lab.out || echo ${N}_FAIL_s$s >> logs/queue_lab.out
