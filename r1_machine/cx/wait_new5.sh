#!/bin/bash
cd /workspace/cx; source /venv/main/bin/activate
SSHC="ssh -o StrictHostKeyChecking=no -o ConnectTimeout=20 -p 44011"
until $SSHC root@96.241.192.5 'grep -q NEW5_DONE /workspace/cx/logs/queue_new5.out' 2>/dev/null; do sleep 300; done
rsync -az -e "$SSHC" root@96.241.192.5:/workspace/cx/runs/NG_s96.pt root@96.241.192.5:/workspace/cx/runs/SENC_s400.pt runs/
rsync -az -e "$SSHC" root@96.241.192.5:/workspace/cx/logs/NG_s96.log root@96.241.192.5:/workspace/cx/logs/SENC_s400.log logs/
python eval_mix.py NG_s96 SENC_s400 UT10_s96 UT10_s400 > logs/new5_eval.log 2>&1; python paired_boot.py UT10_s96 NG_s96 > logs/new5_boot1.log 2>&1; python paired_boot.py UT10_s400 SENC_s400 > logs/new5_boot2.log 2>&1; echo NEW5A_DONE
