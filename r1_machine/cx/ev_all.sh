#!/bin/bash
cd /workspace/cx; PY=/venv/main/bin/python
G='EV=ev_* TR=ep_trimb0,ep_buyfrac,ep_sellfrac,ep_ltr0,ep_dep EVTR=ev_c1,ev_r1,ev_s1,ev_nt4,ev_tr4,ev_qu4,ev_nt16,ev_tr16,ev_qu16,ev_nt64,ev_tr64,ev_qu64,ep_trimb0,ep_buyfrac,ep_sellfrac,ep_ltr0,ep_dep'
for r in 1 2 0 3; do
  $PY lvl1.py $r 20 > logs/lvl1_r$r.log 2>&1
  b=/dev/shm/pred/STW4T_s96.npy; [ $r = 0 ] && b=/dev/shm/pred/STQU_s96.npy
  $PY lvl7.py $r /dev/shm/pred/TQU.npy $G > logs/lvl7ev_r${r}_tqu.log 2>&1
  $PY lvl7.py $r $b $G > logs/lvl7ev_r${r}_stu.log 2>&1
done
echo EV_ALL_DONE > logs/ev_all.done
