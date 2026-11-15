#!/bin/bash
# Support box after NEW2: RS2k_s96 (periodic zero-state reset every 2000 rows, train+infer; dozken +0.012 for GRU) and HSKIP_s96 (head also sees current-row features), U18 recipe, paired with UT10_s96 (eval on main). Never stops the machine.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q NEW2_DONE logs/queue_new2.out 2>/dev/null; do sleep 120; done
B="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tch10.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --seed 96"
python train.py --name RS2k_s96 $B --reset 2000 > logs/RS2k_s96.log 2>&1 &
sleep 120; python train.py --name HSKIP_s96 $B --hskip 1 > logs/HSKIP_s96.log 2>&1 &
wait
echo NEW3_DONE
