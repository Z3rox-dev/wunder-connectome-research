#!/bin/bash
# Confirmation with 4 new seeds of the sqrt sub-market composition weights for the large tick (10-28: +.0006 on one pair, within noise).
cd /workspace/cx
bash job_x.sh TWS "--seqw data/train_seqw_cluster_sqrt.npy" 700 800 900 1000
