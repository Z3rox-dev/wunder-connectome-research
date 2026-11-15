#!/bin/bash
# SCORED-ROW FOCUS (public write-up jy447: scored-row fine-tune +.0071 on their base): kr students of E8RY with --maskfloor 0 (unscored rows get ~0 weight
# in labels and KD; train rows weighted by predicted P(scored), valid rows by the true mask) vs maskfloor .1 (STE8Y pair .6927). A-side chain. Waits SEED_QB_DONE.
export CX_NOPIN=1 CX_FASTSCAN=1
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -qx SEED_QB_DONE logs/queue_lab.out; do sleep 30; done
SK="--addvalid v1 --vrep 3 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tchE8RY.npy --kd 30 --unmix 1 --sside 48 --lr 0.001 --kdreg 0.5,0.5,0.5,2 --hier 128 --dist 1.0 --compile 1 --evals 4 --graph 1 --maskfloor 0.0"
python train.py --name STMF0_s96 $SK --seed 96 > logs/STMF0_s96.log 2>&1 &
sleep 60
python train.py --name STMF0_s197 $SK --seed 197 > logs/STMF0_s197.log 2>&1 &
wait
python eval_mix.py STMF0_s96 STMF0_s197 > logs/mf0_eval.log 2>&1
{ python plots/v2abs.py STMF0_s96 STMF0_s197 STE8Y_s96 STE8Y_s197; python plots/v2ens.py STMF0_s96+STMF0_s197 STE8Y_s96+STE8Y_s197; } > logs/mf0.log 2>&1
echo MF0_DONE >> logs/queue_lab.out
