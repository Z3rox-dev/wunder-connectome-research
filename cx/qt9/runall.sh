#!/bin/bash
cd /workspace/cx/qt9
for p in RT86b_mirrorB_int8 RT86ab_mirrorAB_int8 RT86abg_mirrorAB_Fmir_int8 RT86a2_mirrorA_seed300_int8; do
  /venv/main/bin/python chk_nofile.py /workspace/sub_$p 200 9 4 chk/$p.npz > chk/$p.log 2>&1
  echo "$p exit $?" >> chk/runall.status
done
echo ALLDONE >> chk/runall.status
