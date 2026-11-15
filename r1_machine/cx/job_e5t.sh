#!/bin/bash
# PERIOD-TRANSFER test of the 5-vs-8-epoch hypothesis (support-3): train-only label members at 5 epochs (LE5TF2 s900-1200, fast chunk 2000 = LE8TF2 recipe)
# vs existing LE8TF2 s900-1200 (8 ep); 4-member ensembles judged on ALL valid (later period). Never stops machines; never submits.
export CX_NOPIN=1 CX_FASTSCAN=1
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null
for p in "900 1000" "1100 1200"; do set -- $p
  ./queue_lab.sh LE5TF2 0 "--epochs 5 --vrep 0 --graph 1 --chunk 2000" $1 &
  sleep 45
  ./queue_lab.sh LE5TF2 0 "--epochs 5 --vrep 0 --graph 1 --chunk 2000" $2 &
  wait
done
python eval_mix.py LE8TF2_s900 LE8TF2_s1000 LE8TF2_s1100 LE8TF2_s1200 > logs/e5t_ctrl.log 2>&1
python eval_mix.py LE5TF2_s900 LE5TF2_s1000 LE5TF2_s1100 LE5TF2_s1200 > logs/e5t.log 2>&1
echo E5T_DONE >> logs/queue_lab.out
