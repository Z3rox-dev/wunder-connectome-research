#!/bin/bash
# Full-precision i0 volumes (CX_V32=1: x16 + fp32 residual, fetch_vol32.py) for label members, LE8T recipe, train-only, all valid (fp32) vs LE8T s700-1000.
cd /workspace/cx
CX_V32=1 bash job_x.sh V32 "" 700 800 900 1000
