#!/bin/bash
# 11-10 main: member-level tests of the level-encoding variants of the exact decode (train-only, LE8T recipe): QE2 (CX_QTD=2, linear levels), then QE3 (CX_QTD=3, + old-unmix levels). Started by hand when the GPU is free.
cd /workspace/cx; rm -f logs/QE2_queue.status logs/QE3_queue.status
CX_QTD=2 ./job_qtd.sh QE2 300 400 500 > logs/QE2_queue.log 2>&1
CX_QTD=3 ./job_qtd.sh QE3 300 400 500 > logs/QE3_queue.log 2>&1
