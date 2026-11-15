#!/bin/bash
# full V2 run + smoke report + routing check for repacked packages.  usage: fx_smkchain.sh "NAME1 NAME2 ..." REF TAG      (zips in /workspace/out/NAME.zip, reference run SMK_REF)
cd /workspace/cx; PY=/venv/main/bin/python; L="$1"; REF=$2; TAG=$3
for n in $L; do ( cd /workspace/out && rm -rf $n && mkdir $n && cd $n && python3 -c "import zipfile; zipfile.ZipFile(\"../$n.zip\").extractall(\".\")" ); done
for n in $L; do ( $PY run_pkg_v2.py /workspace/out/$n SMK_$n v2 8 > logs/smk_$n.log 2>&1 ) & done; wait
rm -f /dev/shm/pred/_mom_*.npy
for n in $L; do OMP_NUM_THREADS=4 $PY fx_smk.py $n $REF >> logs/smk_$n.log 2>&1; done
for n in $L; do OMP_NUM_THREADS=2 $PY fx_route_pq.py /workspace/out/$n /workspace/wnn_connectome_starterpack/datasets/valid.parquet data/valid_unit.npy >> logs/smk_$n.log 2>&1; done
echo SMKCHAIN_DONE > logs/smkchain_$TAG.done
