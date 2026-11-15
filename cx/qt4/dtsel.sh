#!/bin/bash
# choose N0 per regime: the smallest N0 for which the first 12 bins are all resolved, then the full run
cd /workspace/cx/qt4
for R in 0 1 2 3; do
  for N0 in 1 2 3 4 5 6; do
    if OMP_NUM_THREADS=1 /venv/main/bin/python dtsolve4.py $R $N0 12 2>&1 | grep -q "UNRESOLVED\|share 0\.[0-8]"; then continue; fi
    echo "R$R N0=$N0"; OMP_NUM_THREADS=1 /venv/main/bin/python dtsolve4.py $R $N0 2>&1 | tail -3; break
  done
done
