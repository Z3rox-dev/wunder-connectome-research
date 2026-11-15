#!/bin/bash
# Main box: as soon as the support box finishes RS2k_s96/HSKIP_s96, pull the ckpts and evaluate vs UT10_s96 (eval only; no training on main).
cd /workspace/cx; source /venv/main/bin/activate
SSHC="ssh -o StrictHostKeyChecking=no -o ConnectTimeout=20 -p 44011"
until $SSHC root@96.241.192.5 'grep -q NEW3_DONE /workspace/cx/logs/queue_new3.out' 2>/dev/null; do sleep 300; done
rsync -az -e "$SSHC" root@96.241.192.5:/workspace/cx/runs/RS2k_s96.pt root@96.241.192.5:/workspace/cx/runs/HSKIP_s96.pt runs/
rsync -az -e "$SSHC" root@96.241.192.5:/workspace/cx/logs/RS2k_s96.log root@96.241.192.5:/workspace/cx/logs/HSKIP_s96.log logs/
python eval_mix.py RS2k_s96 HSKIP_s96 UT10_s96 > logs/new3_eval.log 2>&1; python paired_boot.py UT10_s96 RS2k_s96 HSKIP_s96 > logs/new3_boot.log 2>&1; echo NEW3A_DONE
