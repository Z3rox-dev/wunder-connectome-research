#!/bin/bash
# Relaunch of the path-signature screen after fixing sxd (9 features, not 27). Marker X_SIG_DONE / X_SIG_FAIL.
cd /workspace/cx
CX_SIG=1 bash job_x.sh SIG "" 700 800 900 1000
