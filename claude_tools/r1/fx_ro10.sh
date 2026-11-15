#!/bin/bash
# readout endpoints (w15 = 0.0 and 1.0 on regimes 0, 1, 2) for honest nets, to simulate state-dependent readouts outside r3:
#   STW5T_s96 (valid-aware generalist), SPC4M_r2 (r2 twin specialist), SPC4M_r1 (r1 twin specialist), SPC4_r0 (r0 gate partner twin)
cd /workspace/cx; PY=/venv/main/bin/python; LOG=logs/fx_ro10.log; : > $LOG
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=4 CX_EVAL_BS=12 CX_NOPIN=1 CX_FASTSCAN=1
ck() { case $1 in STW5T_s96) echo runs_h/STW5T_s96.pt;; *) echo runs_x/$1.pt;; esac; }
for n in STW5T_s96 SPC4M_r2 SPC4M_r1 SPC4_r0; do f=$(ck $n)
  for t in lo:0.0 hi:1.0; do tag=${t%%:*}; w=${t##*:}
    $PY patch_ro.py $f runs_x/${n}_q$tag.pt W:0=$w W:1=$w W:2=$w | tail -1 >> $LOG
    $PY fx_infer_hold.py ${n}_q$tag=runs_x/${n}_q$tag.pt >> $LOG 2>&1; $PY infer_w5.py ${n}_q$tag runs_x/${n}_q$tag.pt amp >> $LOG 2>&1; rm -f runs_x/${n}_q$tag.pt
  done
done
echo RO10_DONE >> $LOG
