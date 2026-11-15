#!/bin/bash
cd /workspace/cx; source /venv/main/bin/activate 2>/dev/null || export PATH=/opt/conda/bin:$PATH
python make_aux4b.py valid train > logs/make_aux4b.log 2>&1 && echo AUX4_DONE >> logs/queue_q.out || echo AUX4_FAIL >> logs/queue_q.out
