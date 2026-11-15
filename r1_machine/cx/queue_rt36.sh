#!/bin/bash
# RT36 (hypothesis from the RT31 site loss): large-tick teacher WITHOUT the valid-trained minGRU label members: TA (4 TCN label members, all valid)
# mixed 1:1 with the OLD production teacher tch12R2 -> LX-recipe B students QD_s96/s197 -> RT36 = A PA x2 / B QD x2 + LX_s96. Never stops machines; never submits.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ln -sf /dev/shm/train_tchTA.npy data/train_tchTA.npy; ln -sf /dev/shm/valid_tchTA.npy data/valid_tchTA.npy
python teacher.py TA LE8TCNA_s96 LE8TCNA_s197 LE8TCNA_s300 LE8TCNA_s400 > logs/teacher_TA2.log 2>&1
python mix_teacher.py /dev/shm/train_tchOT.npy /dev/shm/train_tch12R2.npy /dev/shm/train_tchTA.npy > logs/mix_OT.log 2>&1
ls /dev/shm/valid_tchOT.npy || exit 1
B="--subset data/subset_all.npy --addvalid all --vrep 3 --kdreg 0.5,0.5,0.5,2 --sx 256,2048 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher /dev/shm/train_tchOT.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128 --compile 1 --evals 2"
for s in 96 197; do python train.py --name QD_s$s $B --seed $s > logs/QD_s$s.log 2>&1; done
python make_csub6.py sub/RT36 --a runs/PA_s96_last.pt runs/PA_s197_last.pt --b runs/QD_s96_last.pt runs/QD_s197_last.pt runs/LX_s96_last.pt > logs/rt36_build.log 2>&1
ref311/bin/python check_submission.py sub/RT36 40 > logs/check_RT36_40.log 2>&1
cp sub/RT36.zip /workspace/submission_RT36_B_oldplusTCN.zip; echo RT36_DONE >> logs/queue_lab.out
