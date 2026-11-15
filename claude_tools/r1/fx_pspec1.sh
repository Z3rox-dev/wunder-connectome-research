#!/bin/bash
# production specialists, first batch (regimes where the twin test matches the net exactly): mirrored r2, unmirrored r1 and r0 partner; then mirrored r1
. /workspace/cx/fx_pspec_lib.sh
D=audit_wl5/agyF; MIR="--mirror exact --pmirror 0.5 --mirreg 1,2,3"
pst PSPEC1_START
waitslot; pspec PW5CT4MF_s96_r2 $D/PW5CT4MF_s96.pt 2 rglru-H192-k4-c1536-g80 96 2.0 $MIR
waitslot; pspec PW5CT4F_s300_r1 $D/PW5CT4F_s300.pt 1 rglru-H192-k4-c1536-g60 300 3.0 --mirror ""
waitslot; pspec PW5CT4F_s300_r0 $D/PW5CT4F_s300.pt 0 rglru-H192-k4-c1536-g60 300 3.0 --mirror ""
waitslot; pspec PW5CT4MF_s96_r1 $D/PW5CT4MF_s96.pt 1 rglru-H192-k4-c1536-g80 96 3.0 $MIR
pst PSPEC1_DONE
