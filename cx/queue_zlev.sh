#!/bin/bash
# Adversarial-validation follow-up: zero the LEVEL copy of the period-shifted volume columns (diffs/unmix kept). Train-only members, judge = all valid vs LE8T same seeds.
cd /workspace/cx
CX_ZLEV=22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,74,75,76,77,78,79,80,81,82,83,84,85,86,87,88,89,90,91,92,93,94,95 bash job_x.sh ZV2 "" 700 800 900 1000
CX_ZLEV=74,75,76,77,78,79,80,81,82,83,84,85,86,87,88,89,90,91,92,93,94,95 bash job_x.sh ZV1 "" 700 800 900 1000
