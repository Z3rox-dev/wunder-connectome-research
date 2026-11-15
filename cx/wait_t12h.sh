#!/bin/bash
cd /workspace/cx; source /venv/main/bin/activate
SSHC="ssh -o StrictHostKeyChecking=no -o ConnectTimeout=20 -p 44011"; R=root@96.241.192.5
until $SSHC $R 'grep -q T12H_DONE /workspace/cx/logs/queue_t12h.out' 2>/dev/null; do sleep 300; done
rsync -az -e "$SSHC" $R:/workspace/cx/runs/T12H_s96.pt $R:/workspace/cx/runs/T12H_s197.pt runs/; rsync -az -e "$SSHC" $R:/workspace/cx/logs/T12H_s96.log $R:/workspace/cx/logs/T12H_s197.log logs/
python eval_mix.py T12H_s96 T12H_s197 T12S_s96 T12S_s197 HIER_s96 HIER_s197 UT10_s96 UT10_s197 > logs/t12h_eval.log 2>&1
python paired_boot.py UT10_s96 T12H_s96 T12S_s96 HIER_s96 > logs/t12h_boot1.log 2>&1; python paired_boot.py UT10_s197 T12H_s197 T12S_s197 HIER_s197 > logs/t12h_boot2.log 2>&1; echo T12HA_DONE
