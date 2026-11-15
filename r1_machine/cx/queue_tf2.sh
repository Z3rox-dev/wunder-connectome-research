#!/bin/bash
# Hint from the #1 (Discord 10-30: 'never used their gru'): small regularised causal transformers as LABEL members with the modern recipe
# (the 10-25 test was 6x256 k512 with V1 in training -> memorised, V2 .670). Train-only, judge all valid vs LE8T s700-1000; teacher-only family.
cd /workspace/cx
GRAPH=0 bash job_x.sh TFa "--cell tf-k256-s256-h4 --hid 192 --layers 3" 700 800 900 1000
GRAPH=0 bash job_x.sh TFb "--cell tf-k64-s256-h4 --hid 192 --layers 2" 700 800 900 1000
