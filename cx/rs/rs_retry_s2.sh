#!/bin/bash
# s2: after its own share (RS_DONE_1), rerun the main trials that failed for a full disk on main (rs/configs_retry.txt) -> rs/results_R.tsv, marker RS_DONE_R
cd /workspace/cx
until grep -qx RS_DONE_1 logs/queue_lab.out; do sleep 60; done
CFG=rs/configs_retry.txt TAGR=R rs/rs_run2.sh 0 1
