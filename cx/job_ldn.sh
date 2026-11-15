#!/bin/bash
# LDN confirmation: label member with 33 bins + CE weight 2 (LE8F recipe otherwise), seed $1; then V2 vs LE8F same seed. Usage: job_ldn.sh SEED TEACHERFILE [NAME EXTRA]
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_NOPIN=1 CX_FASTSCAN=1
s=$1; T=$2; N=${3:-LDN}; X=${4:---nb~33~--dist~2.0}; X=${X//\~/ }
L="--addvalid v1 --vrep 3 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 8 --maskw data/train_pm.npy --teacher $T --kd 0 --unmix 1 --sside 48 --lr 0.001 --kdreg 0.5,0.5,0.5,2 --hier 128 --dist 1.0 --compile 1 --evals 4 --nseq 0 --graph 1"
python train.py --name ${N}_s$s $L $X --seed $s > logs/${N}_s$s.log 2>&1 || { echo ${N}_FAIL_s$s >> logs/queue_lab.out; exit 1; }
python eval_mix.py ${N}_s$s LE8F_s$s > /dev/null 2>&1; python plots/v2abs.py ${N}_s$s LE8F_s$s > logs/${N}_cmp_s$s.log 2>&1
echo ${N}_DONE_s$s >> logs/queue_lab.out
