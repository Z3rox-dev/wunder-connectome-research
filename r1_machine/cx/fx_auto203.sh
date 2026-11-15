#!/bin/bash
# waits for the wave-3 production nets, then builds RT203 (all specialists at kd 1000: r3 8 epochs, r0 partner 8 epochs, r1 / r2 strong, minGRU pair strong) and RT203a (same with the 4-epoch GLA, in case the 8-epoch GLA is late)
cd /workspace/cx
need() { for n in "$@"; do until grep -q "PSPEC_OK $n " logs/fx_pspec.log; do sleep 10; done; done; }
need PW5CT6_s96_r3e PW5CT4F_s96_r0e PW5CT4MF_s96_r2s PW5CT4MF_s96_r1s PW5CT6F_s300_r1s MA15CT4F_s96_r0s MA25CT4F_s197_r0s
C="MG1=runs/MA15CT4F_s96_r0s.pt MG2=runs/MA25CT4F_s197_r0s.pt R0P=runs_x/PW5CT4F_s96_r0e Y0=0.35 R1M=runs_x/PW5CT4MF_s96_r1s R1U=runs_x/PW5CT6F_s300_r1s R2N=runs_x/PW5CT4MF_s96_r2s Y2=0.15 R3A=runs_x/PW5CT6_s96_r3e W3A=0.45 W3B=0.55 Y3=0.40"
env $C R3B=runs_x/PW5GCT4_s197_r3z ./fx_build191.sh RT203a > logs/build_RT203a.log 2>&1; echo "AUTO203A_DONE $(date -u +%T)" >> logs/fx_auto203.log
need PW5GCT4_s197_r3e
env $C R3B=runs_x/PW5GCT4_s197_r3e ./fx_build191.sh RT203 > logs/build_RT203.log 2>&1; echo "AUTO203_DONE $(date -u +%T)" >> logs/fx_auto203.log
