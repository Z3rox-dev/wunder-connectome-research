#!/bin/bash
# Main box: REAL large set with the large-tick gen-2 teacher (proxy VAlxG: V2 +0.0011/+0.0003, large +0.0003/+0.0010).
# Teacher LGR = large-tick train rows .5 teacher12 + .5 mean(LX x6), other train rows teacher12, valid rows R2.
# LXG_s96/s197 here, LXG_s300/s400 on the support box after its RT2b job; then build RT4 = A BV3GF_T12H_s96/s197 + B LXG x4.
# Never stops any machine; never submits.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
rm -f /dev/shm/train_tchLG.npy /dev/shm/valid_tchLG.npy
python teacher_lg.py LGR /dev/shm/valid_tch12R2.npy LX_s96_last LX_s197_last LX_s300_last LX_s400_last LX_s700_last LX_s800_last > logs/teacher_lgr.log 2>&1
for f in train valid; do scp -q -P 44011 /dev/shm/${f}_tchLGR.npy root@96.241.192.5:/workspace/cx/data/ < /dev/null; done
ssh -o ConnectTimeout=15 -p 44011 root@96.241.192.5 'cd /workspace/cx; nohup bash -c "./queue_lgrs.sh > logs/queue_lgrs.log 2>&1" > /dev/null 2>&1 < /dev/null &' < /dev/null
B="--subset data/subset_all.npy --addvalid all --vrep 3 --kdreg 0.5,0.5,0.5,2 --sx 256,2048 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher /dev/shm/train_tchLGR.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128"
python train.py --name LXG_s96 $B --seed 96 > logs/LXG_s96.log 2>&1 &
sleep 120; python train.py --name LXG_s197 $B --seed 197 > logs/LXG_s197.log 2>&1 &
wait
until ssh -o ConnectTimeout=15 -p 44011 root@96.241.192.5 'grep -q LGRS_DONE /workspace/cx/logs/queue_lgrs.out' < /dev/null 2>/dev/null; do sleep 300; done
for s in 300 400; do scp -q -P 44011 root@96.241.192.5:/workspace/cx/runs/LXG_s${s}_last.pt runs/ < /dev/null; done
python make_csub6.py sub/RT4 --a runs/BV3GF_T12H_s96_last.pt runs/BV3GF_T12H_s197_last.pt --b runs/LXG_s96_last.pt runs/LXG_s197_last.pt runs/LXG_s300_last.pt runs/LXG_s400_last.pt > logs/rt4_build.log 2>&1
ref311/bin/python check_submission.py sub/RT4 300 > logs/check_RT4_300.log 2>&1
cp sub/RT4.zip /workspace/submission_RT4_routed_A2gen2_B4largetickteacher.zip; echo RT4_DONE > logs/queue_lgr.out
