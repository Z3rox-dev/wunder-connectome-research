#!/bin/bash
# Copy code + data to the second support box 57067954 (RTX 4090, Ontario, wnn-support-2). Small files first. Never stops any machine.
SSHC="ssh -p 7774 -o StrictHostKeyChecking=no"; H=root@142.115.153.129; DST=$H:/workspace/cx
$SSHC $H 'mkdir -p /workspace/cx/data /workspace/cx/runs /workspace/cx/logs /workspace/cx/plots' < /dev/null
cd /workspace/cx
rsync -a -e "$SSHC" *.py *.sh $DST/
rsync -a -e "$SSHC" plots/*.py $DST/plots/
rsync -a -e "$SSHC" runs/pnl*.pt runs/regime_clf.npz runs/VAkr_s96.pt runs/VAkr_s197.pt runs/VAkr_s197_last.pt runs/VAlx_s96.pt runs/VAlx_s197.pt runs/VAlx_s96_last.pt runs/VAlx_s197_last.pt runs/VA_s96.pt runs/VA_s197.pt $DST/runs/
rsync -a -e "$SSHC" data/train_unit.npy data/valid_unit.npy data/train_seq.npy data/valid_seq.npy data/subset_all.npy data/valid_m.npy data/valid_y.npy data/train_y.npy data/train_pm.npy data/valid_pm_fromv2.npy $DST/data/
rsync -a -e "$SSHC" /dev/shm/train_tch12.npy /dev/shm/valid_tch12.npy /dev/shm/valid_tch12R2.npy /dev/shm/train_tchG.npy /dev/shm/valid_tchG.npy /dev/shm/train_tchLGR.npy /dev/shm/valid_tchLGR.npy $DST/data/
$SSHC $H 'cd /workspace/cx/data; ln -sf train_tch12.npy train_tch12R2.npy' < /dev/null
rsync -a -e "$SSHC" data/valid_x.npy $DST/data/
rsync -a -e "$SSHC" data/train_x.npy $DST/data/
echo SYNC_DONE
