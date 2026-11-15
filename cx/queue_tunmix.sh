#!/bin/bash
# Main box (light GPU job next to BV3): post-nonlinear ICA on the 4 trade blocks (i0 dp/dv, i1 dp/dv), excluding rows where that instrument's quotes changed. Writes runs/pnl_<lo>_<hi>.pt. Never stops any machine.
cd /workspace/cx; source /venv/main/bin/activate
python pnlflow.py 44:48 0:22 > logs/pnl_44_48.log 2>&1
python pnlflow.py 48:52 0:22 > logs/pnl_48_52.log 2>&1
python pnlflow.py 96:100 52:74 > logs/pnl_96_100.log 2>&1
python pnlflow.py 100:104 52:74 > logs/pnl_100_104.log 2>&1; echo TUNMIX_DONE
