#!/bin/bash
# Recipe audit, part 3: model options never screened with the current recipe. Train-only, judge all valid vs LE8T s700-1000 (caches regenerated if needed).
cd /workspace/cx
bash job_x.sh K4 "--cell mingru-H192-k4" 700 800 900 1000
bash job_x.sh MH4 "--mh 4" 700 800 900 1000
bash job_x.sh HM "--headmlp 256" 700 800 900 1000
bash job_x.sh D1 "--cell mingru-H192-d1" 700 800 900 1000
