#!/bin/bash
# New family: gated linear attention (matrix state, mLSTM/Mamba-2 style) as label members, LE8T recipe, train-only, judge all valid vs LE8T s700-1000.
cd /workspace/cx
bash job_x.sh GLA "--cell gla-H4-k32-c50" 700 800 900 1000
