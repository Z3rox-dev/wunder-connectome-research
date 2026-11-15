#!/bin/bash
# Main box: when support finishes SENC_s300/WCD_s96 (NEW4_DONE), pull and evaluate vs UT10_s300.
cd /workspace/cx; source /venv/main/bin/activate
SSHC="ssh -o StrictHostKeyChecking=no -o ConnectTimeout=20 -p 44011"
until $SSHC root@96.241.192.5 'grep -q NEW4_DONE /workspace/cx/logs/queue_new4.out' 2>/dev/null; do sleep 300; done
rsync -az -e "$SSHC" root@96.241.192.5:/workspace/cx/runs/SENC_s300.pt root@96.241.192.5:/workspace/cx/runs/WCD_s96.pt runs/
rsync -az -e "$SSHC" root@96.241.192.5:/workspace/cx/logs/SENC_s300.log root@96.241.192.5:/workspace/cx/logs/WCD_s96.log logs/
python eval_mix.py SENC_s300 WCD_s96 UT10_s300 UT10_s96 > logs/new4_eval.log 2>&1; python paired_boot.py UT10_s300 SENC_s300 > logs/new4_boot1.log 2>&1; python paired_boot.py UT10_s96 WCD_s96 > logs/new4_boot2.log 2>&1; echo NEW4A_DONE
