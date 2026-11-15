#!/bin/bash
# Main box: as soon as the support box finishes QAGE_s96/SENC_s96, pull the ckpts and evaluate vs UT10_s96.
cd /workspace/cx; source /venv/main/bin/activate
SSHC="ssh -o StrictHostKeyChecking=no -o ConnectTimeout=20 -p 44011"
until $SSHC root@96.241.192.5 'grep -q NEW2_DONE /workspace/cx/logs/queue_new2.out' 2>/dev/null; do sleep 300; done
rsync -az -e "$SSHC" root@96.241.192.5:/workspace/cx/runs/QAGE_s96.pt root@96.241.192.5:/workspace/cx/runs/SENC_s96.pt runs/
rsync -az -e "$SSHC" root@96.241.192.5:/workspace/cx/logs/QAGE_s96.log root@96.241.192.5:/workspace/cx/logs/SENC_s96.log logs/
python eval_mix.py QAGE_s96 SENC_s96 UT10_s96 > logs/new2a_eval.log 2>&1; python paired_boot.py UT10_s96 QAGE_s96 SENC_s96 > logs/new2a_boot.log 2>&1; echo NEW2A_DONE
