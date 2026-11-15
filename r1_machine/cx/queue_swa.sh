#!/bin/bash
# main: curriculum (swap share 1 -> 0 linearly on small ticks, 16 ep => ~8 ep of i0) LE8SWA, then same-box controls LE8TM (plain LE8T recipe), seeds 700-1000.
cd /workspace/cx
bash job_x.sh SWA "--swap2 1.0 --swap2anneal 1 --swap2reg 0,1,2 --epochs 16" 700 800 900 1000 > logs/job_swa.out 2>&1
bash job_x.sh TM "" 700 800 900 1000 > logs/job_tm.out 2>&1
source /venv/main/bin/activate; CX_FASTSCAN=1 python cmp_g.py LE8SWA LE8TM 700 800 900 1000 > logs/cmp_swa.log 2>&1; echo CMP_SWA_DONE >> logs/cmp_swa.log
