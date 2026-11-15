#!/bin/bash
# SWAP2 queue (main): wait SWA build -> GPU labels/mask (valid, train) -> copy to s2 -> label members LE8SW2 (LE8T recipe + --swap2 0.5, 16 ep)
# main seeds 700 800 900 1000 (judge vs cached LE8T), s2 seeds 300 400 500 600 (judge vs same-box LE8PCTL). Markers in logs/queue_lab.out. Never stops machines.
cd /workspace/cx; source /venv/main/bin/activate
S2="ssh -o StrictHostKeyChecking=no -o ConnectTimeout=15 -p 7774 root@142.115.153.129"; SCP="scp -o StrictHostKeyChecking=no -P 7774"
until grep -qxE 'SWA_(DONE|FAIL)' logs/swap2_build.log; do sleep 30; done
grep -qx SWA_FAIL logs/swap2_build.log && { echo SW2_FAIL >> logs/queue_lab.out; exit 1; }
python swap2/build_gpu.py valid > logs/swap2_gpu_valid.log 2>&1 && python swap2/build_gpu.py train > logs/swap2_gpu_train.log 2>&1 || { echo SW2_FAIL >> logs/queue_lab.out; exit 1; }
echo SW2_DATA_DONE >> logs/queue_lab.out
CX_FASTSCAN=1 python train.py --name SW2SMOKE --addvalid v1 --vrep 0 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 0.01 --teacher data/train_tch10.npy --kd 0 --unmix 1 --sside 48 --lr 0.001 --kdreg 0.5,0.5,0.5,2 --hier 128 --dist 1.0 --compile 0 --evals 0 --nseq 0 --fast 1 --graph 0 --maskw data/train_pm.npy --swap2 0.5 > logs/sw2smoke.log 2>&1 || { echo SW2_FAIL >> logs/queue_lab.out; exit 1; }
$SCP data/train_swa.npy data/train_swy.npy data/train_swpm.npy data/valid_swa.npy data/valid_swy.npy data/valid_swpm.npy root@142.115.153.129:/workspace/cx/data/ && \
$SCP train.py cmp_g.py root@142.115.153.129:/workspace/cx/ && \
$S2 'cd /workspace/cx; setsid nohup bash job_x.sh SW2 "--swap2 0.5 --epochs 16" 300 400 500 600 > logs/job_sw2.out 2>&1 < /dev/null &' || echo SW2_S2_FAIL >> logs/queue_lab.out
bash job_x.sh SW2 "--swap2 0.5 --epochs 16" 700 800 900 1000 > logs/job_sw2.out 2>&1
