#!/bin/bash
# after fx_pspecB: r0 specialist of the gate partner that RT117 really uses (PW5CT4F_s96, unmirrored, g80), mild setting
. /workspace/cx/fx_pspec_lib.sh
for i in $(seq 1 540); do grep -q "PSPECB_DONE" $PLOG && break; sleep 20; done
pst PSPECB2_START
pspec PW5CT4F_s96_r0 audit_wl5/agyF/PW5CT4F_s96.pt 0 rglru-H192-k4-c1536-g80 96 3.0 --mirror ""
pst PSPECB2_DONE
