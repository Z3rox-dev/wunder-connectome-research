#!/bin/bash
cd /workspace/cx; PY=/venv/main/bin/python
G='EP=ep_* E1=ep_e1,ep_n1,ep_e1n TR=ep_trimb0,ep_buyfrac,ep_sellfrac,ep_ltr0,ep_dep QR=ep_qretb,ep_qreta,ep_linitb,ep_linita,ep_retimb I1=ep_trimb1,ep_ltr1,ep_i1imb'
$PY lvl7.py 3 /dev/shm/pred/STW4T_s96.npy $G > logs/lvl7_r3_w4.log 2>&1
for r in 1 2 0; do
  $PY lvl1.py $r 20 > logs/lvl1_r$r.log 2>&1
  $PY lvl7.py $r /dev/shm/pred/TQU.npy $G > logs/lvl7_r${r}_tqu.log 2>&1
  $PY lvl7.py $r /dev/shm/pred/STW4T_s96.npy $G > logs/lvl7_r${r}_w4.log 2>&1
done
$PY lvl7.py 0 /dev/shm/pred/STQU_s96.npy $G > logs/lvl7_r0_mg.log 2>&1
echo EP_ALL_DONE > logs/ep_all.done
