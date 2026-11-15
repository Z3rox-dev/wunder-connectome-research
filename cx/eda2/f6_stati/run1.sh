#!/bin/bash
source /venv/main/bin/activate
cd /workspace/cx/eda2/f6_stati
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python s1_windows.py > s1.log 2>&1 && echo S1_DONE >> s1.log || echo S1_FAIL >> s1.log
