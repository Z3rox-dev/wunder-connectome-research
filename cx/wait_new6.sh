#!/bin/bash
cd /workspace/cx; source /venv/main/bin/activate
SSHC="ssh -o StrictHostKeyChecking=no -o ConnectTimeout=20 -p 44011"
until $SSHC root@96.241.192.5 'grep -q NEW6_DONE /workspace/cx/logs/queue_new6.out' 2>/dev/null; do sleep 300; done
rsync -az -e "$SSHC" root@96.241.192.5:/workspace/cx/runs/NG2_s96.pt root@96.241.192.5:/workspace/cx/runs/SE96_s96.pt runs/
rsync -az -e "$SSHC" root@96.241.192.5:/workspace/cx/logs/NG2_s96.log root@96.241.192.5:/workspace/cx/logs/SE96_s96.log logs/
python eval_mix.py NG2_s96 SE96_s96 UT10_s96 > logs/new6_eval.log 2>&1; python paired_boot.py UT10_s96 NG2_s96 > logs/new6_boot1.log 2>&1; python paired_boot.py UT10_s96 SE96_s96 > logs/new6_boot2.log 2>&1; echo NEW6A_DONE
