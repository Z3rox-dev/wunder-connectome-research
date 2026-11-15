#!/bin/bash
# waits for CT_READY on s2, copies the teacher files to main's disk, then releases the main chain
cd /workspace/cx; SSH="ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=20 -p35988 root@ssh6.vast.ai"
until $SSH 'test -f /dev/shm/cl_r/CT_READY' 2>/dev/null; do sleep 30; done
for f in valid_tchCT.npy valid_tchCTF.npy train_tchCT.npy; do
  for try in 1 2 3 4; do scp -o BatchMode=yes -o StrictHostKeyChecking=yes -P 35988 root@ssh6.vast.ai:/dev/shm/cl_r/$f ct/$f.part >/dev/null 2>&1 && mv ct/$f.part ct/$f && break; sleep 20; done
done
ls -la ct/train_tchCT.npy ct/valid_tchCT.npy ct/valid_tchCTF.npy > logs/fetch_ct.log 2>&1 || { echo "CT_FETCH_FAIL $(date -u +%FT%TZ)" >> logs/night_main.status; exit 1; }
[ "$(stat -c %s ct/train_tchCT.npy)" = "848560128" ] || { echo "CT_FETCH_FAIL size $(date -u +%FT%TZ)" >> logs/night_main.status; exit 1; }
ln -sfn train_tchCT.npy ct/train_tchCTF.npy; $SSH 'tail -6 /workspace/cx/logs/ct_build.log' >> logs/fetch_ct.log 2>&1; touch ct/CT_COPIED; echo "CT_COPIED $(date -u +%FT%TZ)" >> logs/night_main.status
