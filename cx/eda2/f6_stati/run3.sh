#!/bin/bash
source /venv/main/bin/activate
cd /workspace/cx/eda2/f6_stati
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python s3_events.py > s3.log 2>&1 && echo S3_DONE >> s3.log || echo S3_FAIL >> s3.log
