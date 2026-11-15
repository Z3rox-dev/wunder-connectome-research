#!/bin/bash
# Wave 4, lane A (11-15): r3 RG production chain: wait for the 16-epoch net (_r3f), then 8 more epochs (_r3g = 24 epochs).
cd /workspace/cx
until grep -q "PSPEC_OK PW5CT6_s96_r3f " logs/fx_pspec.log; do sleep 10; done
I_RG3=runs_x/PW5CT6_s96_r3f.pt ./fx_prodk3.sh 1000 g 8.0 0.0004 "rg3"
echo "CHAINA_DONE $(date -u +%T)" >> logs/fx_chain.log
