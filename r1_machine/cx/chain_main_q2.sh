#!/bin/bash
# 11-10 main: wait for the cross-fit members QDW (train + V2 x3), build the cross-fitted F-step teacher MQAF, ship it to s2:/dev/shm.
cd /workspace/cx; export CX_QTD=1 CX_FASTSCAN=1; ST=logs/chain_main_q.status; SSH="ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -p35988"
echo "START $(date -u +%T)" >> $ST
n=0; until [ "$(grep -c "QDW_s.*_DONE" logs/INW_queue.status 2>/dev/null)" = "3" ]; do sleep 20; n=$((n+1)); if grep -q "FAIL" logs/INW_queue.status 2>/dev/null; then echo "QDW_FAIL $(date -u +%T)" >> $ST; exit 1; fi; [ $n -gt 360 ] && { echo timeout >> $ST; exit 1; }; done
echo "QDW_DONE $(date -u +%T)" >> $ST
/venv/main/bin/python mix_qtd.py MQAF E8ARTK.orig QDF_s96,QDF_s197,QDF_s300:QDW_s96,QDW_s197,QDW_s300 0.5 xfit data/ > logs/mix_MQAF.log 2>&1 || { echo MQAF_FAIL >> $ST; exit 1; }
grep -q MIXQ_DONE logs/mix_MQAF.log || { echo MQAF_INCOMPLETE >> $ST; exit 1; }
rsync -a -e "$SSH" data/valid_tchMQAF.npy root@ssh6.vast.ai:/dev/shm/valid_tchMQAF.npy.tmp && $SSH root@ssh6.vast.ai 'mv /dev/shm/valid_tchMQAF.npy.tmp /dev/shm/valid_tchMQAF.npy' && echo "F_TEACHER_SHIPPED $(date -u +%T)" >> $ST
