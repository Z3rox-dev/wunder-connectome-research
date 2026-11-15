#!/bin/bash
# RT35 large-tick side: production TCN-only teacher TA (4 LE8TCNA, all valid) -> TCN-weighted teacher LTA3 = (TA + TA + E8A)/3 (~2:1 TCN, best large-tick
# mix locally: r3 .4362) -> LX-recipe B students QC_s96/s197 (subset_all + all valid x3). Never stops machines; never submits.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ln -sf /dev/shm/train_tchTA.npy data/train_tchTA.npy; ln -sf /dev/shm/valid_tchTA.npy data/valid_tchTA.npy
python teacher.py TA LE8TCNA_s96 LE8TCNA_s197 LE8TCNA_s300 LE8TCNA_s400 > logs/teacher_TA.log 2>&1
python mix_teacher.py /dev/shm/train_tchLTA3.npy /dev/shm/train_tchTA.npy /dev/shm/train_tchTA.npy /dev/shm/train_tchE8A.npy > logs/mix_LTA3.log 2>&1
rm -f /dev/shm/train_tchTA.npy /dev/shm/valid_tchTA.npy
B="--subset data/subset_all.npy --addvalid all --vrep 3 --kdreg 0.5,0.5,0.5,2 --sx 256,2048 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher /dev/shm/train_tchLTA3.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128 --compile 1 --evals 2"
for s in 96 197; do python train.py --name QC_s$s $B --seed $s > logs/QC_s$s.log 2>&1; done
echo QC2_DONE >> logs/queue_lab.out
