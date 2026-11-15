#!/bin/bash
# After T12H2_DONE: ensemble comparison and official check of U23 = T12H_s96 + T12H_s197 + T12H_s300 (HIER students of teacher12). Never stops any machine; never submits.
cd /workspace/cx; source /venv/main/bin/activate
until grep -q T12H2_DONE logs/queue_lit18.out 2>/dev/null; do sleep 300; done
python - <<'PY'
import numpy as np
zs = [np.load(f'/dev/shm/q_{n}.npz') for n in ('T12H_s96', 'T12H_s197', 'T12H_s300')]
np.savez('/dev/shm/q_ENS_T12H3.npz', v=np.mean([z['v'].astype(np.float32) for z in zs], 0).astype(np.float16), h=np.mean([z['h'].astype(np.float32) for z in zs], 0).astype(np.float16))
PY
python paired_boot.py ENS_UT3 ENS_T12H3 ENS_HIER3 ENS_T12S3 > logs/u23_boot.log 2>&1; python eval_mix.py ENS_T12H3 ENS_HIER3 ENS_T12S3 ENS_UT3 > logs/u23_eval.log 2>&1
python make_csub5.py sub/U23_t12h3 sub/U19_t10x3 runs/T12H_s96.pt runs/T12H_s197.pt runs/T12H_s300.pt > logs/u23_build.log 2>&1
ref311/bin/python check_submission.py sub/U23_t12h3 1873 > logs/check_U23_full.log 2>&1; echo CHECK_U23_DONE >> logs/check_U23_full.log; echo U23_DONE
