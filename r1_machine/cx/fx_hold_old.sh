#!/bin/bash
# older site-scored packages on the 400 held-out train pieces
cd /workspace/out/old; PY=/venv/main/bin/python
while pgrep -f fx_hold_prod.sh > /dev/null; do sleep 10; done
for z in submission_*.zip; do n=$(echo $z | sed 's/submission_\(RT[0-9a-z]*\)_.*/\1/'); [ -d $n ] || { mkdir $n; (cd $n && $PY -c "import zipfile; zipfile.ZipFile('../$z').extractall('.')"); }; done
cd /workspace/cx
run() { n=$1; [ -s /dev/shm/pred_hold/$n.npy ] || $PY fx_run_pkg_hold.py /workspace/out/old/$n $n 14 > logs/fx_hold_$n.log 2>&1; }
( run RT98; run RT85; run RT56b; run RT58; run RT77 ) &
( run RT96; run RT91ab; run RT63; run RT58b; run RT86b ) &
( run RT97; run RT84xa; run RT52; run RT65 ) &
wait
echo HOLD_OLD_DONE >> logs/fx_hold_old.log
