#!/bin/bash
cd /workspace/cx; source /venv/main/bin/activate
SSHC="ssh -o StrictHostKeyChecking=no -o ConnectTimeout=20 -p 44011"; R=root@96.241.192.5
until $SSHC $R 'grep -q T12B_DONE /workspace/cx/logs/queue_t12b.out' 2>/dev/null; do sleep 300; done
rsync -az -e "$SSHC" $R:/workspace/cx/runs/T12S_s300.pt $R:/workspace/cx/runs/T12S_s400.pt runs/; rsync -az -e "$SSHC" $R:/workspace/cx/logs/T12S_s300.log $R:/workspace/cx/logs/T12S_s400.log logs/
python eval_mix.py T12S_s300 T12S_s400 SENC_s300 SENC_s400 UT10_s300 UT10_s400 > logs/t12b_eval.log 2>&1
python paired_boot.py SENC_s300 T12S_s300 > logs/t12b_boot1.log 2>&1; python paired_boot.py SENC_s400 T12S_s400 > logs/t12b_boot2.log 2>&1; echo T12BA_DONE
