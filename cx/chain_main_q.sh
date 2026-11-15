#!/bin/bash
# 11-10 main side of the "exact volume decode" production: ship the LQA members to s2, train the cross-fit members QDW (train + V2 x3), build the cross-fitted F-step teacher, ship it to s2.
cd /workspace/cx; export CX_QTD=1 CX_FASTSCAN=1; ST=logs/chain_main_q.status; SSH="ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -p35988"
waitst() { n=0; until grep -q "$1" "$2" 2>/dev/null; do sleep 20; n=$((n+1)); if grep -q "${1%_DONE}_FAIL" "$2" 2>/dev/null; then echo "$1 FAILED" >> $ST; return 1; fi; [ $n -gt 360 ] && { echo "timeout $1" >> $ST; return 1; }; done; }
rm -f logs/INW_queue.status
waitst LQA_s96_DONE logs/PROD_queue.status && waitst LQA_s197_DONE logs/PROD_queue.status || exit 1
rsync -a -e "$SSH" runs/LQA_s96.pt runs/LQA_s197.pt root@ssh6.vast.ai:/workspace/cx/runs/ && echo SHIPPED_96_197 >> $ST
(setsid nohup ./job_inw.sh QDW 96 "" > /dev/null 2>&1 < /dev/null &); sleep 5; (setsid nohup ./job_inw.sh QDW 197 "" > /dev/null 2>&1 < /dev/null &)
waitst LQA_s300_DONE logs/PROD_queue.status || exit 1
rsync -a -e "$SSH" runs/LQA_s300.pt root@ssh6.vast.ai:/workspace/cx/runs/ && echo SHIPPED_300 >> $ST
(setsid nohup ./job_inw.sh QDW 300 "" > /dev/null 2>&1 < /dev/null &)
waitst QDW_s96_DONE logs/INW_queue.status && waitst QDW_s197_DONE logs/INW_queue.status && waitst QDW_s300_DONE logs/INW_queue.status || exit 1
/venv/main/bin/python mix_qtd.py MQAF E8ARTK.orig QDF_s96,QDF_s197,QDF_s300:QDW_s96,QDW_s197,QDW_s300 0.5 xfit data/ > logs/mix_MQAF.log 2>&1 || { echo MQAF_FAIL >> $ST; exit 1; }
grep -q MIXQ_DONE logs/mix_MQAF.log || { echo MQAF_INCOMPLETE >> $ST; exit 1; }
rsync -a -e "$SSH" data/valid_tchMQAF.npy root@ssh6.vast.ai:/dev/shm/valid_tchMQAF.npy.tmp && $SSH root@ssh6.vast.ai 'mv /dev/shm/valid_tchMQAF.npy.tmp /dev/shm/valid_tchMQAF.npy' && echo F_TEACHER_SHIPPED >> $ST
