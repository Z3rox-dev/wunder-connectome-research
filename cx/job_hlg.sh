#!/bin/bash
# HL-Gauss soft bin targets AT LABEL LEVEL (support-3; Farebrother et al. 2024; only tested at student level before = blind): train-only label members
# LE8T recipe + --hlg 0.75 (sigma = .75 x own-bin width), --fast 1 --chunk 2000 (= LE8TF2 control recipe), seeds 900-1200 vs LE8TF2 s900-1200
# (4-ens .6894; ckpts copied here and re-evaluated). Never stops machines; never submits.
export CX_NOPIN=1 CX_FASTSCAN=1
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null
for p in "900 1000" "1100 1200"; do set -- $p
  ./queue_lab.sh LHLG 0 "--epochs 8 --vrep 0 --fast 1 --chunk 2000 --hlg 0.75" $1 &
  sleep 60
  ./queue_lab.sh LHLG 0 "--epochs 8 --vrep 0 --fast 1 --chunk 2000 --hlg 0.75" $2 &
  wait
done
python eval_mix.py LE8TF2_s900 LE8TF2_s1000 LE8TF2_s1100 LE8TF2_s1200 > logs/hlg_ctrl_eval.log 2>&1
{ python plots/v2abs.py LHLG_s900 LHLG_s1000 LHLG_s1100 LHLG_s1200 LE8TF2_s900 LE8TF2_s1000 LE8TF2_s1100 LE8TF2_s1200; python plots/v2ens.py LHLG_s900+LHLG_s1000+LHLG_s1100+LHLG_s1200 LE8TF2_s900+LE8TF2_s1000+LE8TF2_s1100+LE8TF2_s1200; } > logs/hlg.log 2>&1
echo HLG_DONE >> logs/queue_lab.out
