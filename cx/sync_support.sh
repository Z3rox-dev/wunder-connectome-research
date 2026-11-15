#!/bin/bash
# Copy code + the data needed for minGRU training (teacher8/9) to the support box 56305804. Small files first.
SSHC="ssh -p 44011 -o StrictHostKeyChecking=no"; DST=root@96.241.192.5:/workspace/cx
$SSHC root@96.241.192.5 'mkdir -p /workspace/cx/data /workspace/cx/runs /workspace/cx/logs'
cd /workspace/cx
rsync -a -e "$SSHC" *.py *.sh $DST/
rsync -a -e "$SSHC" runs/pnl_*.pt runs/pnl2n_*.pt runs/pnlp_*.pt $DST/runs/
rsync -a -e "$SSHC" data/train_unit.npy data/valid_unit.npy data/train_seq.npy data/valid_seq.npy data/valid_m.npy data/valid_y.npy data/train_y.npy data/train_pm.npy data/train_tch9.npy data/valid_tch9.npy data/train_tch8.npy data/valid_tch8.npy $DST/data/
rsync -a --info=progress2 -e "$SSHC" data/valid_x.npy $DST/data/
rsync -a --info=progress2 -e "$SSHC" data/train_x.npy $DST/data/
echo SYNC_DONE
