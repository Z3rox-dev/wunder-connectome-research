#!/bin/bash
# Main box, after KDW: seed-197 replicas of QAGE / SENC, then pull the seed-96 ckpts from the support box and evaluate all vs UT10. Never stops any machine.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q KDW_DONE logs/queue_kdw.out 2>/dev/null; do sleep 120; done
B="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tch10.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --seed 197"
python train.py --name QAGE_s197 $B --qage 1 > logs/QAGE_s197.log 2>&1 &
sleep 120; python train.py --name SENC_s197 $B --senc 128 > logs/SENC_s197.log 2>&1 &
wait
SSHC="ssh -o StrictHostKeyChecking=no -o ConnectTimeout=20 -p 44011"
until $SSHC root@96.241.192.5 'grep -q NEW2_DONE /workspace/cx/logs/queue_new2.out' 2>/dev/null; do sleep 300; done
rsync -az -e "$SSHC" root@96.241.192.5:/workspace/cx/runs/QAGE_s96.pt root@96.241.192.5:/workspace/cx/runs/SENC_s96.pt runs/
rsync -az -e "$SSHC" root@96.241.192.5:/workspace/cx/logs/QAGE_s96.log root@96.241.192.5:/workspace/cx/logs/SENC_s96.log logs/
python eval_mix.py QAGE_s96 SENC_s96 QAGE_s197 SENC_s197 UT10_s96 UT10_s197 > logs/new2_eval.log 2>&1
python paired_boot.py UT10_s96 QAGE_s96 SENC_s96 > logs/new2_boot1.log 2>&1; python paired_boot.py UT10_s197 QAGE_s197 SENC_s197 > logs/new2_boot2.log 2>&1
echo NEW2B_DONE
