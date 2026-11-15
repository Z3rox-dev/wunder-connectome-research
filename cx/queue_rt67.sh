#!/bin/bash
# RT67 = RT52 with Rao-Blackwellised (lookahead-5, rba .5) targets on the B side (large tick), the RT38 idea never site-tested.
# B teacher LTR = 6 LE8RA + 4 LE8TCNRA (RB versions of RT32/RT52's LTA layout) -> lx students QR_s96/s197 (14 ep) -> F step on all valid with LTR (QRF)
# -> RT67 = A PARF x2 / B QRF x2 + LX_s96F (A side and the old-lineage B model identical to RT52). Markers RT67_DONE / RT67_FAIL. Never stops machines; never submits.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1
S2="ssh -o StrictHostKeyChecking=no -o ConnectTimeout=15 -p 7774 root@142.115.153.129"
fail() { echo "RT67_FAIL $1" >> logs/queue_lab.out; exit 1; }
until grep -qx TCNR2_300_DONE logs/queue_lab.out && grep -qx TCNR2_400_DONE logs/queue_lab.out; do grep -qx TCNR2_FAIL logs/queue_lab.out && fail main_tcn; sleep 60; done
until $S2 'grep -qx TCNR2_96_DONE /workspace/cx/logs/queue_lab.out && grep -qx TCNR2_197_DONE /workspace/cx/logs/queue_lab.out' < /dev/null 2>/dev/null; do
  $S2 'grep -qx TCNR2_FAIL /workspace/cx/logs/queue_lab.out' < /dev/null 2>/dev/null && fail s2_tcn; sleep 120; done
for s in 96 197; do scp -q -o StrictHostKeyChecking=no -P 7774 root@142.115.153.129:/workspace/cx/runs/LE8TCNRA_s$s.pt runs/ < /dev/null; done
for s in 96 197 300 400; do [ -s runs/LE8TCNRA_s$s.pt ] || fail fetch_$s; done
ln -sf /dev/shm/train_tchLTR.npy data/train_tchLTR.npy; ln -sf /dev/shm/valid_tchLTR.npy data/valid_tchLTR.npy
python teacher.py LTR LE8RA_s96 LE8RA_s197 LE8RA_s300 LE8RA_s400 LE8RA_s500 LE8RA_s600 LE8TCNRA_s96 LE8TCNRA_s197 LE8TCNRA_s300 LE8TCNRA_s400 > logs/teacher_LTR.log 2>&1
grep -q DONE logs/teacher_LTR.log || fail teacher
echo RT67_TEACHER_DONE >> logs/queue_lab.out
B="--subset data/subset_all.npy --addvalid all --vrep 3 --kdreg 0.5,0.5,0.5,2 --sx 256,2048 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --epochs 14 --maskw data/train_pm.npy --teacher /dev/shm/train_tchLTR.npy --kd 30 --dist 1.0 --lr 0.001 --unmix 1 --sside 48 --hier 128 --compile 1 --evals 2 --graph 1"
python train.py --name QR_s96 $B --seed 96 > logs/QR_s96.log 2>&1 &
sleep 60
python train.py --name QR_s197 $B --seed 197 > logs/QR_s197.log 2>&1 &
wait
for s in 96 197; do [ -s runs/QR_s${s}_last.pt ] || fail student_$s; done
echo RT67_STUDENTS_DONE >> logs/queue_lab.out
H="--validonly all --epochs 3 --lr 0.0002 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --kd 30 --dist 1.0 --unmix 1 --sside 48 --hier 128 --kdreg 0.5,0.5,0.5,2 --evals 1 --compile 1 --graph 1 --sx 256,2048"
for s in 96 197; do python train.py --name QRF_s$s $H --teacher /dev/shm/train_tchLTR.npy --init runs/QR_s${s}_last.pt --seed 7 > logs/QRF_s$s.log 2>&1; done
for s in 96 197; do [ -s runs/QRF_s${s}_last.pt ] || fail fstep_$s; done
python make_csub6.py sub/RT67 --a runs/PARF_s96_last.pt runs/PARF_s197_last.pt --b runs/QRF_s96_last.pt runs/QRF_s197_last.pt runs/LX_s96F_last.pt > logs/rt67_build.log 2>&1 || fail build
ref311/bin/python check_submission.py sub/RT67 40 > logs/check_RT67_40.log 2>&1 || fail check
cp sub/RT67.zip /workspace/submission_RT67_RBteacherB.zip && echo RT67_DONE >> logs/queue_lab.out || fail copy
