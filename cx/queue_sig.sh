#!/bin/bash
# After the transformer screen: path-signature context features (CX_SIG=1: Levy areas of decoded i0 best queues qb, qa, qb-qa at tau 16/128/1024,
# appended to the slow-context block) on label members, train-only, all valid vs LE8T s700-1000.
cd /workspace/cx
until grep -qxE "X_TFb_(DONE|FAIL)" logs/queue_lab.out; do sleep 60; done
CX_SIG=1 bash job_x.sh SIG "" 700 800 900 1000
