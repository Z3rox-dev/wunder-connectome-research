#!/bin/bash
# Rebuild the (faithful, debugging) observatory data for one run: waits for its training to finish, then extracts from <run>_last.pt into viz/site2/.
# usage: viz/build.sh [run]   (default VAlx_s96). Then republish viz/site2/index.html with every viz/site2/*.txt + meta.json + train.json.
RUN=${1:-VAlx_s96}
cd /workspace/cx
while ps aux | grep -q "[t]rain.py --name $RUN "; do sleep 20; done
source /venv/main/bin/activate
python viz/extract.py ${RUN}_last viz/site2 > viz/extract_${RUN}.log 2>&1 || { echo BUILD_FAILED; exit 1; }
python viz/train_extract.py viz/site2 $RUN VA_s96 VAsx_s96 VAlx_s96 VAsxL_s96 >> viz/extract_${RUN}.log 2>&1 || { echo BUILD_FAILED; exit 1; }
rm -f viz/site2/film.bin
ls -la viz/site2
echo BUILD_DONE
