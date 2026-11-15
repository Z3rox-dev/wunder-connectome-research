#!/bin/bash
# fast reserve: full V2 runs of RT194f (fixed readout), RT195f (state readout) and the two references; segment check; smoke; routing
cd /workspace/cx; PY=/venv/main/bin/python; L="RT194f RT195f RT194y040f RT194y100f"
for n in $L; do ( cd /workspace/out && mkdir -p $n && cd $n && python3 -c "import zipfile; zipfile.ZipFile(\"../$n.zip\").extractall(\".\")" ); done
for n in $L; do ( $PY run_pkg_v2.py /workspace/out/$n SMK_$n v2 8 > logs/smk_$n.log 2>&1 ) & done; wait
rm -f /dev/shm/pred/_mom_*.npy
$PY fx_prcheck.py v2 SMK_RT195f SMK_RT194y040f SMK_RT194y100f > logs/prcheck_RT195f.log 2>&1
OMP_NUM_THREADS=4 $PY fx_smk.py RT194f RT186f >> logs/smk_RT194f.log 2>&1
OMP_NUM_THREADS=4 $PY fx_smk.py RT195f RT194f >> logs/smk_RT195f.log 2>&1
for n in RT194f RT195f; do OMP_NUM_THREADS=2 $PY fx_route_pq.py /workspace/out/$n /workspace/wnn_connectome_starterpack/datasets/valid.parquet data/valid_unit.npy >> logs/smk_$n.log 2>&1; done
echo PRCHAIN2_DONE > logs/prchain2.done
