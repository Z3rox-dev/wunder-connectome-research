#!/bin/bash
cd /workspace/cx; source /venv/main/bin/activate
SSHC="ssh -o StrictHostKeyChecking=no -o ConnectTimeout=20 -p 44011"
until $SSHC root@96.241.192.5 'grep -q NEW7_DONE /workspace/cx/logs/queue_new7.out' 2>/dev/null; do sleep 300; done
rsync -az -e "$SSHC" root@96.241.192.5:/workspace/cx/runs/SE96_s197.pt root@96.241.192.5:/workspace/cx/runs/SE96_s300.pt runs/
rsync -az -e "$SSHC" root@96.241.192.5:/workspace/cx/logs/SE96_s197.log root@96.241.192.5:/workspace/cx/logs/SE96_s300.log logs/
python eval_mix.py SE96_s197 SE96_s300 UT10_s197 UT10_s300 > logs/new7_eval.log 2>&1; python paired_boot.py UT10_s197 SE96_s197 > logs/new7_boot1.log 2>&1; python paired_boot.py UT10_s300 SE96_s300 > logs/new7_boot2.log 2>&1; echo NEW7A_DONE
