#!/bin/bash
# U23b = T12H_s96 + T12H_s197 + T12H_s400: build + official check. Never stops any machine; never submits.
cd /workspace/cx; source /venv/main/bin/activate
python make_csub5.py sub/U23b_t12h3b sub/U19_t10x3 runs/T12H_s96.pt runs/T12H_s197.pt runs/T12H_s400.pt > logs/u23b_build.log 2>&1
ref311/bin/python check_submission.py sub/U23b_t12h3b 1873 > logs/check_U23b_full.log 2>&1; echo CHECK_U23B_DONE >> logs/check_U23b_full.log; echo U23B_DONE
