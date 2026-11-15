#!/bin/bash
set -e
cd /workspace/cx
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1 TORCHINDUCTOR_COMPILE_THREADS=1

cat << 'EOF' > /workspace/cx/run_s2_g7_stage12.sh
#!/bin/bash
set -e
cd /workspace/cx
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1 TORCHINDUCTOR_COMPILE_THREADS=1

COMMON_S1="--epochs 14 --lr 0.001 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --maskfloor 0.1 --kd 30 --dist 1.0 --unmix 1 --sside 48 --hier 128 --kdreg 0.5,0.5,0.5,2 --addvalid all --subset data/subset_all.npy --vrep 3 --evals 2 --compile 1 --graph 1 --fast 1"
COMMON_F="--epochs 2 --lr 0.0003 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --kd 25 --dist 1.0 --unmix 1 --sside 48 --hier 128 --kdreg 0.5,0.5,0.5,2 --validonly all --vrep 3 --evals 2 --compile 1 --graph 1 --fast 1"

echo "=== [s2 S1+S2 1/3] QB7_TK25_s96 (Stage-1 14ep on G7B_OOF + Stage-2 F-step) ==="
python3 train.py --name QB7_TK25_s96 $COMMON_S1 --tick 1 --nb 25 --sx 256,2048 --teacher /dev/shm/train_tchG7B_oof.npy --seed 96 > logs/QB7_TK25_s96.log 2>&1
grep EVAL logs/QB7_TK25_s96.log
python3 train.py --name QB7RF_TK25_s96 $COMMON_F --tick 1 --nb 25 --hskip 3 --sx 256,2048 --init runs/QB7_TK25_s96_last.pt --teacher /dev/shm/train_tchG7B_oof.npy --seed 501 > logs/QB7RF_TK25_s96.log 2>&1
grep EVAL logs/QB7RF_TK25_s96.log

echo "=== [s2 S1+S2 2/3] QB7_TK15E_s197 (Stage-1 14ep on G7B_OOF + Stage-2 F-step) ==="
python3 train.py --name QB7_TK15E_s197 $COMMON_S1 --tick 3 --nb 15 --sx 256,2048 --teacher /dev/shm/train_tchG7B_oof.npy --seed 197 > logs/QB7_TK15E_s197.log 2>&1
grep EVAL logs/QB7_TK15E_s197.log
python3 train.py --name QB7RF_TK15E_s197 $COMMON_F --tick 3 --nb 15 --hskip 3 --sx 256,2048 --init runs/QB7_TK15E_s197_last.pt --teacher /dev/shm/train_tchG7B_oof.npy --seed 502 > logs/QB7RF_TK15E_s197.log 2>&1
grep EVAL logs/QB7RF_TK15E_s197.log

echo "=== [s2 S1+S2 3/3] QB7_TK40E_s96 (Stage-1 14ep on G7B_OOF + Stage-2 F-step) ==="
python3 train.py --name QB7_TK40E_s96 $COMMON_S1 --tick 5 --nb 40 --sx 256,2048 --teacher /dev/shm/train_tchG7B_oof.npy --seed 96 > logs/QB7_TK40E_s96.log 2>&1
grep EVAL logs/QB7_TK40E_s96.log
python3 train.py --name QB7RF_TK40E_s96 $COMMON_F --tick 5 --nb 40 --hskip 3 --sx 256,2048 --init runs/QB7_TK40E_s96_last.pt --teacher /dev/shm/train_tchG7B_oof.npy --seed 503 > logs/QB7RF_TK40E_s96.log 2>&1
grep EVAL logs/QB7RF_TK40E_s96.log

scp -P 42914 /workspace/cx/runs/QB7*_last.pt root@173.207.82.138:/workspace/cx/runs/
echo "S2 FULL 2-STAGE G7 MODELS COMPLETE!"
EOF

scp -P 35988 /workspace/cx/run_s2_g7_stage12.sh root@ssh6.vast.ai:/workspace/cx/
ssh -p 35988 root@ssh6.vast.ai "chmod +x /workspace/cx/run_s2_g7_stage12.sh && /workspace/cx/run_s2_g7_stage12.sh" &
S2_PID=$!

COMMON_S1="--epochs 14 --lr 0.001 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --maskfloor 0.1 --kd 30 --dist 1.0 --unmix 1 --sside 48 --hier 128 --kdreg 0.5,0.5,0.5,2 --addvalid all --subset data/subset_all.npy --vrep 3 --evals 2 --compile 1 --graph 1 --fast 1"
COMMON_F="--epochs 2 --lr 0.0003 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --kd 25 --dist 1.0 --unmix 1 --sside 48 --hier 128 --kdreg 0.5,0.5,0.5,2 --validonly all --vrep 3 --evals 2 --compile 1 --graph 1 --fast 1"

echo "=== [main S1+S2 1/3] PA7_TK15E_s197 (Stage-1 14ep on G7A_OOF + Stage-2 F-step) ==="
/venv/main/bin/python train.py --name PA7_TK15E_s197 $COMMON_S1 --tick 3 --nb 15 --teacher /dev/shm/train_tchG7A_oof.npy --seed 197 > logs/PA7_TK15E_s197.log 2>&1
grep EVAL logs/PA7_TK15E_s197.log
/venv/main/bin/python train.py --name PA7RF_TK15E_s197 $COMMON_F --tick 3 --nb 15 --hskip 3 --init runs/PA7_TK15E_s197_last.pt --teacher /dev/shm/train_tchG7A_oof.npy --seed 511 > logs/PA7RF_TK15E_s197.log 2>&1
grep EVAL logs/PA7RF_TK15E_s197.log

echo "=== [main S1+S2 2/3] PA7_TK25_s96 (Stage-1 14ep on G7A_OOF + Stage-2 F-step) ==="
/venv/main/bin/python train.py --name PA7_TK25_s96 $COMMON_S1 --tick 1 --nb 25 --teacher /dev/shm/train_tchG7A_oof.npy --seed 96 > logs/PA7_TK25_s96.log 2>&1
grep EVAL logs/PA7_TK25_s96.log
/venv/main/bin/python train.py --name PA7RF_TK25_s96 $COMMON_F --tick 1 --nb 25 --hskip 3 --init runs/PA7_TK25_s96_last.pt --teacher /dev/shm/train_tchG7A_oof.npy --seed 512 > logs/PA7RF_TK25_s96.log 2>&1
grep EVAL logs/PA7RF_TK25_s96.log

echo "=== [main S1+S2 3/3] PA7_TK40_s96 (Stage-1 14ep on G7A_OOF + Stage-2 F-step) ==="
/venv/main/bin/python train.py --name PA7_TK40_s96 $COMMON_S1 --tick 5 --nb 40 --teacher /dev/shm/train_tchG7A_oof.npy --seed 96 > logs/PA7_TK40_s96.log 2>&1
grep EVAL logs/PA7_TK40_s96.log
/venv/main/bin/python train.py --name PA7RF_TK40_s96 $COMMON_F --tick 5 --nb 40 --hskip 3 --init runs/PA7_TK40_s96_last.pt --teacher /dev/shm/train_tchG7A_oof.npy --seed 513 > logs/PA7RF_TK40_s96.log 2>&1
grep EVAL logs/PA7RF_TK40_s96.log

wait $S2_PID
echo "ALL 6 FULL 2-STAGE G7 MODELS COMPLETE across main and s2!"

