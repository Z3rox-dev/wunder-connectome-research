#!/bin/bash
# Wave 4, lane T (11-15): r3 RG twin chain one step ahead of production: after the 16-epoch twin (SPV_kd1000e16c), 8 more epochs (SPV_kd1000e24c).
cd /workspace/cx
until grep -q "SPEC_OK SPV_kd1000e16c \|SPEC_FAIL SPV_kd1000e16c " logs/fx_spec.log; do sleep 10; done
./fx_twc.sh SPV_kd1000e24c runs_x/SPV_kd1000e16c.pt 3 rg80 ct6 8.0 0.0004 --mirror ""
echo "CHAINT_DONE $(date -u +%T)" >> logs/fx_chain.log
