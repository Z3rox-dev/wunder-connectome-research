#!/bin/bash
# Rebuild cross-fitted lookahead-5 RB targets (deleted earlier for space): data/train_rb5.npy + data/valid_rb5.npy. Marker RB5_DONE / RB5_FAIL in logs/queue_lab.out.
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null; export CX_FASTSCAN=1
python rb_predict.py 5 5 RB5_f0 RB5_f1 > logs/rb5_train.log 2>&1 && python rb_predict_valid.py 5 5 RB5_f0 RB5_f1 > logs/rb5_valid.log 2>&1 && echo RB5_DONE >> logs/queue_lab.out || echo RB5_FAIL >> logs/queue_lab.out
