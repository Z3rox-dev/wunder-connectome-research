#!/bin/bash
# Main box. Waits for HLG_s96/KDC_s96 (started by queue_lit1), evaluates them, then sweeps the metric-aligned KD weighting (KDY): c=0.2 seed 96, c=0.5 seed 197, c=2.0 seed 96, plus GMOM; then replicas QAGE_s197/SENC_s197 and the joint NEW2 evaluation. Never stops any machine.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
while ps -o args -C python | grep -q "train.py --name \(HLG\|KDC\)_s96"; do sleep 120; done
python eval_mix.py HLG_s96 KDC_s96 UT10_s96 > logs/lit1_eval.log 2>&1; python paired_boot.py UT10_s96 HLG_s96 KDC_s96 > logs/lit1_boot.log 2>&1; echo LIT1_DONE >> logs/queue_lit1.out
B="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher data/train_tch10.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1"
python train.py --name KDYc02_s96 $B --seed 96 --kdyw 0.2 --kdws y > logs/KDYc02_s96.log 2>&1 &
sleep 120; python train.py --name KDY_s197 $B --seed 197 --kdyw 0.5 --kdws y > logs/KDY_s197.log 2>&1 &
wait
python eval_mix.py KDYc02_s96 KDY_s197 UT10_s96 UT10_s197 > logs/kdy2_eval.log 2>&1; python paired_boot.py UT10_s96 KDYc02_s96 > logs/kdy2_boot1.log 2>&1; python paired_boot.py UT10_s197 KDY_s197 > logs/kdy2_boot2.log 2>&1; echo KDY2_DONE
python train.py --name KDYc2_s96 $B --seed 96 --kdyw 2.0 --kdws y > logs/KDYc2_s96.log 2>&1 &
sleep 120; python train.py --name GMOM_s96 $B --seed 96 --gmom 0.99 > logs/GMOM_s96.log 2>&1 &
wait
python eval_mix.py KDYc2_s96 GMOM_s96 UT10_s96 > logs/kdy3_eval.log 2>&1; python paired_boot.py UT10_s96 KDYc2_s96 GMOM_s96 > logs/kdy3_boot.log 2>&1; echo KDY3_DONE
python train.py --name QAGE_s197 $B --seed 197 --qage 1 > logs/QAGE_s197.log 2>&1 &
sleep 120; python train.py --name SENC_s197 $B --seed 197 --senc 128 > logs/SENC_s197.log 2>&1 &
wait
SSHC="ssh -o StrictHostKeyChecking=no -o ConnectTimeout=20 -p 44011"
until $SSHC root@96.241.192.5 'grep -q NEW2_DONE /workspace/cx/logs/queue_new2.out' 2>/dev/null; do sleep 300; done
rsync -az -e "$SSHC" root@96.241.192.5:/workspace/cx/runs/QAGE_s96.pt root@96.241.192.5:/workspace/cx/runs/SENC_s96.pt runs/
python eval_mix.py QAGE_s96 SENC_s96 QAGE_s197 SENC_s197 UT10_s96 UT10_s197 > logs/new2_eval.log 2>&1
python paired_boot.py UT10_s96 QAGE_s96 SENC_s96 > logs/new2_boot1.log 2>&1; python paired_boot.py UT10_s197 QAGE_s197 SENC_s197 > logs/new2_boot2.log 2>&1
echo NEW2B_DONE
