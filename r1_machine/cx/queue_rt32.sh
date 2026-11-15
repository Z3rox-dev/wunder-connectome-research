#!/bin/bash
# RT32 (LIGHTER + TCN large-tick teacher): production teacher LTA = 6 LE8A (minGRU, all valid) + 4 LE8TCNA (TCN, all valid);
# B students QB_s96/s197 (LX recipe, LTA, subset_all + all valid x3); package A = PA_s96/s197, B = QB_s96, QB_s197, LX_s96 (old teacher, diversity)
# -> 3 B models instead of 4 (~13% less compute; RT31 took 60m7s on site). Starts after the STNK confound test on main. Never stops machines; never submits.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q ST_STNK_DONE logs/queue_lab.out 2>/dev/null; do sleep 60; done
get() { until timeout 30 ssh -p $1 -o StrictHostKeyChecking=no root@$2 "grep -q 'DONE best' /workspace/cx/logs/$3.log" < /dev/null 2>/dev/null; do sleep 60; done; scp -q -P $1 -o StrictHostKeyChecking=no root@$2:/workspace/cx/runs/$3.pt runs/ < /dev/null; }
get 7774 142.115.153.129 LE8TCNA_s96; get 7774 142.115.153.129 LE8TCNA_s197; get 15893 183.88.235.132 LE8TCNA_s300; get 35768 154.68.174.226 LE8TCNA_s400
rm -f /dev/shm/train_tchNK.npy /dev/shm/valid_tchNK.npy /dev/shm/train_tchLT.npy /dev/shm/valid_tchLT.npy
ln -sf /dev/shm/train_tchLTA.npy data/train_tchLTA.npy; ln -sf /dev/shm/valid_tchLTA.npy data/valid_tchLTA.npy
python teacher.py LTA LE8A_s96 LE8A_s197 LE8A_s300 LE8A_s400 LE8A_s500 LE8A_s600 LE8TCNA_s96 LE8TCNA_s197 LE8TCNA_s300 LE8TCNA_s400 > logs/teacher_LTA.log 2>&1
B="--subset data/subset_all.npy --addvalid all --vrep 3 --kdreg 0.5,0.5,0.5,2 --sx 256,2048 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher /dev/shm/train_tchLTA.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128 --compile 1 --evals 2"
for s in 96 197; do python train.py --name QB_s$s $B --seed $s > logs/QB_s$s.log 2>&1; done
python make_csub6.py sub/RT32 --a runs/PA_s96_last.pt runs/PA_s197_last.pt --b runs/QB_s96_last.pt runs/QB_s197_last.pt runs/LX_s96_last.pt > logs/rt32_build.log 2>&1
ref311/bin/python check_submission.py sub/RT32 40 > logs/check_RT32_40.log 2>&1
cp sub/RT32.zip /workspace/submission_RT32_LTteacher_A2_B3light.zip; echo RT32_DONE >> logs/queue_lab.out
