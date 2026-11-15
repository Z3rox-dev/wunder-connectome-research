#!/bin/bash
set -e
SSH_OPTS="-o StrictHostKeyChecking=no -p 35988"
SCP_OPTS="-o StrictHostKeyChecking=no -P 35988"
HOST="root@ssh6.vast.ai"

ssh $SSH_OPTS $HOST "mkdir -p /workspace/cx/eda2/f4_prevedibilita /workspace/cx/logs /workspace/cx/runs"
scp $SCP_OPTS /workspace/cx/eda2/f4_prevedibilita/spread_w.npy $HOST:/workspace/cx/eda2/f4_prevedibilita/spread_w.npy
scp $SCP_OPTS /workspace/cx/make_csub6_tkspr.py /workspace/cx/build_train_tchg4.py /workspace/cx/run_s2_g4_students.sh $HOST:/workspace/cx/
scp $SCP_OPTS \
    /workspace/cx/runs/LE8FTK40_s197_last.pt \
    /workspace/cx/runs/LE8FTK40_s300_last.pt \
    /workspace/cx/runs/LE8FTCNATK40_s300_last.pt \
    /workspace/cx/runs/LE8FLRUTK40_s300_last.pt \
    /workspace/cx/runs/LE8V2TCNATK40_s300_last.pt \
    /workspace/cx/runs/LE8V2LRUTK40_s300_last.pt \
    $HOST:/workspace/cx/runs/

echo "Syncing train_tchE8ATK.npy to s2:/dev/shm/..."
scp $SCP_OPTS /dev/shm/train_tchE8ATK.npy $HOST:/dev/shm/train_tchE8ATK.npy

echo "Syncing valid_tchG4A_oof.npy and valid_tchG4B_oof.npy to s2:/dev/shm/..."
scp $SCP_OPTS /dev/shm/valid_tchG4A_oof.npy /dev/shm/valid_tchG4B_oof.npy $HOST:/dev/shm/

echo "Launching run_s2_g4_students.sh on s2..."
ssh $SSH_OPTS $HOST "chmod +x /workspace/cx/run_s2_g4_students.sh && /workspace/cx/run_s2_g4_students.sh"

