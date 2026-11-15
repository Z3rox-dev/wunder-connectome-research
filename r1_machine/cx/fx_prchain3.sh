#!/bin/bash
# third rung: full V2 runs of RT191f (fixed readout), RT192f (state readout) and the two references; segment check; smoke; routing
cd /workspace/cx; PY=/venv/main/bin/python; L="RT191f RT192f RT191y040f RT191y100f"
for n in $L; do ( cd /workspace/out && mkdir -p $n && cd $n && python3 -c "import zipfile; zipfile.ZipFile(\"../$n.zip\").extractall(\".\")" ); done
for n in $L; do ( $PY run_pkg_v2.py /workspace/out/$n SMK_$n v2 8 > logs/smk_$n.log 2>&1 ) & done; wait
rm -f /dev/shm/pred/_mom_*.npy
$PY fx_prcheck.py v2 SMK_RT192f SMK_RT191y040f SMK_RT191y100f > logs/prcheck_RT192f.log 2>&1
OMP_NUM_THREADS=4 $PY fx_smk.py RT191f RT183f >> logs/smk_RT191f.log 2>&1
OMP_NUM_THREADS=4 $PY fx_smk.py RT192f RT190f >> logs/smk_RT192f.log 2>&1
for n in RT191f RT192f; do OMP_NUM_THREADS=2 $PY fx_route_pq.py /workspace/out/$n /workspace/wnn_connectome_starterpack/datasets/valid.parquet data/valid_unit.npy >> logs/smk_$n.log 2>&1; done
echo PRCHAIN3_DONE > logs/prchain3.done
