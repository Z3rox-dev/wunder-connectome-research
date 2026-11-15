#!/bin/bash
cd /workspace/cx; PY=/venv/main/bin/python
G='BK0=bk_b0*,bk_a0*,bk_im0* XB=bk_b1*,bk_a1*,bk_im1*,bk_xb*,bk_xa* ALLBK=bk_*'
for r in 3 1; do
  $PY lvl1.py $r 20 > logs/lvl1_r$r.log 2>&1
  $PY lvl7.py $r /dev/shm/pred/STW4T_s96.npy $G > logs/lvl7bk_r${r}_w4.log 2>&1
done
echo BK_DONE > logs/bk_all.done
