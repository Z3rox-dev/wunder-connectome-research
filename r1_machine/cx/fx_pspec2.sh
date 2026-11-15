#!/bin/bash
# production specialists, second batch: the two r3 nets of the record (RG from teacher CT6, GLA from teacher CT4), fine-tuned on the r3 sequences with the CT6 train teacher
. /workspace/cx/fx_pspec_lib.sh
D=audit_wl5/agyF
pst PSPEC2_START
sleep 40
waitslot; pspec PW5CT6F_s96_r3 runs_x/PW5CT6F_s96.pt 3 rglru-H192-k4-c1536-g80 96 2.0 --mirror ""
waitslot; pspec PW5GCT4F_s197_r3 $D/PW5GCT4F_s197.pt 3 gla-H6-k8-d32-c1536-g60 197 2.0 --mirror ""
pst PSPEC2_DONE
