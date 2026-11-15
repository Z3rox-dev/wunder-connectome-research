#!/bin/bash
# 4 more seeds (700-1000) of validation x1 on the large tick vs x3, same platform (main): settles r3-noc1 sign before the RT65 site result.
cd /workspace/cx
bash job_x.sh VR3b "--vrep 3" 700 800 900 1000
bash job_x.sh VR31b "--vrepsl 3,1" 700 800 900 1000
