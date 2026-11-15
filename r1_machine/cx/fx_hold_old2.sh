#!/bin/bash
cd /workspace/out; PY=/venv/main/bin/python
for z in old2_submission_*.zip; do n=$(echo $z | sed 's/old2_submission_\(RT[0-9a-zA-Z]*\)_.*/\1/'); [ -d old/$n ] || { mkdir -p old/$n; (cd old/$n && $PY -c "import zipfile; zipfile.ZipFile('../../$z').extractall('.')"); }; done
cd /workspace/cx
# smoke of RT120 on V2 first (finite predictions, like the site)
$PY run_pkg_v2.py /workspace/out/RT120 SMK_RT120 v2 14 > logs/fx_smk_RT120.log 2>&1
run() { n=$1; [ -s /workspace/pred_hold/$n.npy ] || $PY fx_run_pkg_hold.py /workspace/out/old/$n $n 14 > logs/fx_hold_$n.log 2>&1; }
( run RT85nf; run RT88ab; run RT80 ) &
( run RT85x11; run RT89ab; run RT86ab ) &
( run RT85pBA; run RT87b ) &
wait
echo HOLD_OLD2_DONE >> logs/fx_hold_old2.log
