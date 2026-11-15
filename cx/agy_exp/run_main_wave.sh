#!/bin/bash
set -e
cd /workspace/cx
mkdir -p /dev/shm/agy_ct4 /workspace/cx/agy_exp/runs /workspace/cx/agy_exp/logs

# Clean up any temporary Step-2 readout sweep .npy files that aren't needed later
rm -f /dev/shm/pred_v2/STW5CT4N_s96_ro*.npy /dev/shm/pred_v2/STW5GCT4N_s197_ro*.npy
rm -f /dev/shm/pred_hold/T_STW5CT4N_s96_ro105.npy /dev/shm/pred_hold/T_STW5GCT4N_s197_ro105.npy

# Stream CT4 teachers from s2 if not already present on main
if [ ! -s /dev/shm/agy_ct4/valid_tchCT4.npy ]; then
  echo "[SYNC] Streaming valid_tchCT4.npy from s2..."
  ssh -p 35988 root@3.87.100.167 'cat /dev/shm/agy_ct4/valid_tchCT4.npy' > /dev/shm/agy_ct4/valid_tchCT4.tmp.npy
  mv /dev/shm/agy_ct4/valid_tchCT4.tmp.npy /dev/shm/agy_ct4/valid_tchCT4.npy
fi
if [ ! -s /dev/shm/agy_ct4/train_tchCT4.npy ]; then
  echo "[SYNC] Streaming train_tchCT4.npy from s2..."
  ssh -p 35988 root@3.87.100.167 'cat /dev/shm/agy_ct4/train_tchCT4.npy' > /dev/shm/agy_ct4/train_tchCT4.tmp.npy
  mv /dev/shm/agy_ct4/train_tchCT4.tmp.npy /dev/shm/agy_ct4/train_tchCT4.npy
fi
ls -lh /dev/shm/agy_ct4/
df -h / /dev/shm

echo "[PHASE 1] F-step on PW5CT4_s96 and PW5CT4_s300"
bash /workspace/cx/agy_exp/run_ct4f_main.sh

echo "[PHASE 2] Mirrored r1/r2 PW5CT4M_s96 -> PW5CT4MF_s96"
bash /workspace/cx/agy_exp/run_ct4m_main.sh

df -h / /dev/shm
echo "=== MAIN_WAVE_DONE $(date -u +%FT%TZ) ==="
