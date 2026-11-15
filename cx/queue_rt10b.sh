#!/bin/bash
# Resume RT10 after the main reboot: LXG_s96/s197 are done; retrain LXG_s300/s400 (interrupted), then build + check RT10; then the LGK6 proxies.
# Never stops any machine; never submits.
cd /workspace/cx; source /venv/main/bin/activate; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
B="--subset data/subset_all.npy --addvalid all --vrep 3 --kdreg 0.5,0.5,0.5,3 --kd 20 --sx 128,1024 --wd 0.06 --hier 96 --mse 0.05 --dist 1.0 --lr 0.001 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --compile 1 --evals 4 --maskw data/train_pm.npy --teacher /dev/shm/train_tch12R2.npy --unmix 1 --sside 48"
python train.py --name LXG_s300 $B --seed 300 > logs/LXG_s300.log 2>&1 &
sleep 90; python train.py --name LXG_s400 $B --seed 400 > logs/LXG_s400.log 2>&1 &
wait
python make_csub6.py sub/RT10 --a runs/BV3GF_T12H_s96_last.pt runs/BV3GF_T12H_s197_last.pt --b runs/LXG_s96_last.pt runs/LXG_s197_last.pt runs/LXG_s300_last.pt runs/LXG_s400_last.pt > logs/rt10_build.log 2>&1
ref311/bin/python check_submission.py sub/RT10 300 > logs/check_RT10_300.log 2>&1
cp sub/RT10.zip /workspace/submission_RT10_routed_A2gen2_B4hp07wd06lowmemorization.zip; echo RT10_DONE > logs/queue_rt10.out
HP="--lr+0.001+--kdreg+0.5~0.5~0.5~3+--sx+128~1024+--wd+0.03"
./queue_hp3x.sh LGK6:96:$HP+--wd+0.06+--kdreg+0.5~0.5~0.5~6,LGK6:197:$HP+--wd+0.06+--kdreg+0.5~0.5~0.5~6,LGK6:300:$HP+--wd+0.06+--kdreg+0.5~0.5~0.5~6 /dev/shm/train_tch12.npy
