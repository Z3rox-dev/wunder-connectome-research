#!/bin/bash
# Hypothesis: test = harder period -> upweight the least predictable train sequences (within regime; ETT per-seq score). Judge: all valid and its hardest half.
cd /workspace/cx
bash job_x.sh HW1 "--seqw data/train_seqw_hard1.npy" 700 800 900 1000
bash job_x.sh HW3 "--seqw data/train_seqw_hard3.npy" 700 800 900 1000
