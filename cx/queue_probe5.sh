#!/bin/bash
# Main box, after BU19 and the 3-layer runs: information probes with 5 rows of lookahead. Never stops the machine.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q BU19_DONE logs/queue_bu19.out 2>/dev/null && grep -q L3_DONE logs/queue_l3.out 2>/dev/null; do sleep 120; done
B="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 4 --maskw data/train_pm.npy --dist 1.0 --lr 0.001 --unmix 1 --seed 96"
run3() { python train.py --name $1 $B $2 > logs/$1.log 2>&1 & sleep 120; python train.py --name $3 $B $4 > logs/$3.log 2>&1 & sleep 120; python train.py --name $5 $B $6 > logs/$5.log 2>&1 & wait; }
run3 PB5_i0vol "--look 5:22-44" PB5_i0px "--look 5:0-22" PB5_i0tr "--look 5:44-52"
run3 PB5_i1 "--look 5:52-104" PB5_extra "--look 5:104-112" PB_none_main ""
echo PROBE5_DONE
