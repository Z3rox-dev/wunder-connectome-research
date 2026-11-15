#!/bin/bash
# readout grid on the CLEAN train-period holdout: honest STW5T_s96 with per-regime w15 (y/z readout mix) and temperature patches; torch path
cd /workspace/cx; PY=/venv/main/bin/python; export CX_NOPIN=1
mkdir -p runs_x/ro; A=""
for r in 0 1 2 3; do for w in 0.0 0.2 0.8 1.0; do n=W${r}_${w}; [ -s runs_x/ro/$n.pt ] || $PY patch_ro.py runs_h/STW5T_s96.pt runs_x/ro/$n.pt W:$r=$w > /dev/null; A="$A RO_$n=runs_x/ro/$n.pt"; done
  for t in 0.85 1.15; do n=T${r}_${t}; [ -s runs_x/ro/$n.pt ] || $PY patch_ro.py runs_h/STW5T_s96.pt runs_x/ro/$n.pt T:$r=$t > /dev/null; A="$A RO_$n=runs_x/ro/$n.pt"; done; done
$PY fx_infer_hold.py $A > logs/fx_rogrid_inf.log 2>&1
for r in 0 1 2 3; do L=""; for w in 0.0 0.2 0.8 1.0; do L="$L T_RO_W${r}_${w}"; done; for t in 0.85 1.15; do L="$L T_RO_T${r}_${t}"; done
  echo "##### regime $r" >> logs/fx_rogrid.log; $PY fx_hj.py T_STW5T_s96 $L 2>&1 | grep -A 9 "== r$r hold\|^  r$r " | cut -c1-330 >> logs/fx_rogrid.log; done
echo ROGRID_DONE >> logs/fx_rogrid.log
