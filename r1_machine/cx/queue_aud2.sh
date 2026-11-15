#!/bin/bash
# Recipe audit, part 2 (not covered on 10-28): structured encoder sizes and chunk (truncated BPTT) length. Train-only, judge all valid vs LE8T s700-1000.
cd /workspace/cx
bash job_x.sh ENC2 "--sside 96 --hier 192" 700 800 900 1000
bash job_x.sh CH2K "--chunk 2000" 700 800 900 1000
bash job_x.sh CH500 "--chunk 500" 700 800 900 1000
