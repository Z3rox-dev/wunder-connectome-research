#!/bin/bash
# HYDRA-STYLE AUXILIARY HEADS (Tran et al. 2020; Allen-Zhu & Li 2020): train-only students of ETT (STETT recipe) + 2 auxiliary heads, each imitating the mean of a DISJOINT half of the
# 6 train-only label members (ETA / ETB), training only (inference unchanged). Hypothesis: forcing the student to reproduce the members' disagreement raises fidelity on the
# teacher-minus-member component (now 52% r0 / 78% r3) -> better students. Judged on ALL valid vs STETT pairs (.6932/.6937). Eager (no CUDA graph).
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1 CX_NOPIN=1
fail() { echo HYDRA_FAIL >> logs/queue_lab.out; exit 1; }
for T in ETA ETB; do ln -sf /dev/shm/train_tch$T.npy data/train_tch$T.npy; ln -sf /dev/shm/valid_tch$T.npy data/valid_tch$T.npy; done
python teacher.py ETA LE8T_s300 LE8T_s400 LE8T_s500 > logs/teacher_ETA.log 2>&1 || fail
python teacher.py ETB LE8T_s600 LE8TF2_s900 LE8TF2_s1000 > logs/teacher_ETB.log 2>&1 || fail
X="--subset data/subset_all.npy --addvalid all --vrep 0 --kdreg 0.5,0.5,0.5,2 --sx 256,2048 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher /dev/shm/train_tchETT.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128 --compile 1 --evals 2 --fast 1 --kdaux ETA,ETB --kdauxw 1.0"
python train.py --name SHY_s96 $X --seed 96 > logs/SHY_s96.log 2>&1 & sleep 90
python train.py --name SHY_s197 $X --seed 197 > logs/SHY_s197.log 2>&1 & wait
for s in 96 197; do [ -f runs/SHY_s${s}_last.pt ] || fail; done
python eval_mix.py SHY_s96 SHY_s197 > /dev/null 2>&1
python plots/allvalid_ens.py SHY_s96+SHY_s197 STETT_s96+STETT_s197 STETT_s300+STETT_s400 SHY_s96 SHY_s197 STETT_s96 STETT_s197 > logs/hydra.log 2>&1
echo HYDRA_DONE >> logs/queue_lab.out
