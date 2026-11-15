#!/bin/bash
set -e
cd /workspace/cx
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1 TORCHINDUCTOR_COMPILE_THREADS=1

echo "=== STEP 1: Build G7 32-Model 3-Grid 100% OOF Super-Teacher ==="
/venv/main/bin/python /workspace/cx/build_tchg7_oof.py

echo "=== STEP 2: Copy valid_tchG7A_oof.npy & valid_tchG7B_oof.npy to s2 for parallel F-step ==="
scp -P 35988 /dev/shm/valid_tchG7A_oof.npy /dev/shm/valid_tchG7B_oof.npy root@ssh6.vast.ai:/dev/shm/

cat << 'EOF' > /workspace/cx/run_s2_g7_fstep.sh
#!/bin/bash
set -e
cd /workspace/cx
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1 TORCHINDUCTOR_COMPILE_THREADS=1
ln -sf /dev/shm/train_tchE8ATK.npy /dev/shm/train_tchG7A_oof.npy
ln -sf /dev/shm/train_tchLTA.npy /dev/shm/train_tchG7B_oof.npy
ln -sf /dev/shm/valid_tchG7A_oof.npy /workspace/cx/data/valid_tchG7A_oof.npy
ln -sf /dev/shm/valid_tchG7B_oof.npy /workspace/cx/data/valid_tchG7B_oof.npy

COMMON_F="--epochs 2 --lr 0.0003 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --kd 25 --dist 1.0 --unmix 1 --sside 48 --hier 128 --kdreg 0.5,0.5,0.5,2 --validonly all --vrep 3 --evals 2 --compile 1 --graph 1 --fast 1"

echo "=== [s2 1/4] QBRF_G7_TK25_s197 ==="
python3 train.py --name QBRF_G7_TK25_s197 $COMMON_F --tick 1 --nb 25 --hskip 3 --sx 256,2048 --init runs/QBTK25_s197_last.pt --teacher /dev/shm/train_tchG7B_oof.npy --seed 412 > logs/QBRF_G7_TK25_s197.log 2>&1
grep EVAL logs/QBRF_G7_TK25_s197.log

echo "=== [s2 2/4] QBRF_G7_TK25_s300 ==="
python3 train.py --name QBRF_G7_TK25_s300 $COMMON_F --tick 1 --nb 25 --hskip 3 --sx 256,2048 --init runs/QBTK25_s300_last.pt --teacher /dev/shm/train_tchG7B_oof.npy --seed 413 > logs/QBRF_G7_TK25_s300.log 2>&1
grep EVAL logs/QBRF_G7_TK25_s300.log

echo "=== [s2 3/4] QBRF_G7_TK15E_s96 ==="
python3 train.py --name QBRF_G7_TK15E_s96 $COMMON_F --tick 3 --nb 15 --hskip 3 --sx 256,2048 --init runs/QBTK15E_s96_last.pt --teacher /dev/shm/train_tchG7B_oof.npy --seed 414 > logs/QBRF_G7_TK15E_s96.log 2>&1
grep EVAL logs/QBRF_G7_TK15E_s96.log

echo "=== [s2 4/4] LXRF_G7_s96 ==="
python3 train.py --name LXRF_G7_s96 $COMMON_F --nb 15 --sx 256,2048 --init runs/LX_s96_last.pt --teacher /dev/shm/train_tchG7B_oof.npy --seed 415 > logs/LXRF_G7_s96.log 2>&1
grep EVAL logs/LXRF_G7_s96.log

scp -P 42914 /workspace/cx/runs/QBRF_G7_*_last.pt /workspace/cx/runs/LXRF_G7_s96_last.pt root@173.207.82.138:/workspace/cx/runs/
echo "S2 G7 F-STEP COMPLETE!"
EOF

scp -P 35988 /workspace/cx/run_s2_g7_fstep.sh root@ssh6.vast.ai:/workspace/cx/
ssh -p 35988 root@ssh6.vast.ai "chmod +x /workspace/cx/run_s2_g7_fstep.sh && /workspace/cx/run_s2_g7_fstep.sh" &
S2_PID=$!

COMMON_F="--epochs 2 --lr 0.0003 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --kd 25 --dist 1.0 --unmix 1 --sside 48 --hier 128 --kdreg 0.5,0.5,0.5,2 --validonly all --vrep 3 --evals 2 --compile 1 --graph 1 --fast 1"

echo "=== [main 1/5] PARF_G7_TK15E_s96 ==="
/venv/main/bin/python train.py --name PARF_G7_TK15E_s96 $COMMON_F --tick 3 --nb 15 --hskip 3 --init runs/PATK15E_s96_last.pt --teacher /dev/shm/train_tchG7A_oof.npy --seed 401 > logs/PARF_G7_TK15E_s96.log 2>&1
grep EVAL logs/PARF_G7_TK15E_s96.log

echo "=== [main 2/5] PARF_G7_TK25_s197 ==="
/venv/main/bin/python train.py --name PARF_G7_TK25_s197 $COMMON_F --tick 1 --nb 25 --hskip 3 --init runs/PATK25_s197_last.pt --teacher /dev/shm/train_tchG7A_oof.npy --seed 402 > logs/PARF_G7_TK25_s197.log 2>&1
grep EVAL logs/PARF_G7_TK25_s197.log

echo "=== [main 3/5] QBRF_G7_TK40E_s96 ==="
/venv/main/bin/python train.py --name QBRF_G7_TK40E_s96 $COMMON_F --tick 5 --nb 40 --hskip 3 --sx 256,2048 --init runs/QBTK40E_s96_last.pt --teacher /dev/shm/train_tchG7B_oof.npy --seed 409 > logs/QBRF_G7_TK40E_s96.log 2>&1
grep EVAL logs/QBRF_G7_TK40E_s96.log

echo "=== [main 4/5] QBRF_G7_TK40E_s197 ==="
/venv/main/bin/python train.py --name QBRF_G7_TK40E_s197 $COMMON_F --tick 5 --nb 40 --hskip 3 --sx 256,2048 --init runs/QBTK40E_s197_last.pt --teacher /dev/shm/train_tchG7B_oof.npy --seed 410 > logs/QBRF_G7_TK40E_s197.log 2>&1
grep EVAL logs/QBRF_G7_TK40E_s197.log

echo "=== [main 5/5] QBRF_G7_TK40E_s300 ==="
/venv/main/bin/python train.py --name QBRF_G7_TK40E_s300 $COMMON_F --tick 5 --nb 40 --hskip 3 --sx 256,2048 --init runs/QBTK40E_s300_last.pt --teacher /dev/shm/train_tchG7B_oof.npy --seed 411 > logs/QBRF_G7_TK40E_s300.log 2>&1
grep EVAL logs/QBRF_G7_TK40E_s300.log

wait $S2_PID
echo "ALL 9 G7 F-STEP MODELS COMPLETE across main and s2!"

