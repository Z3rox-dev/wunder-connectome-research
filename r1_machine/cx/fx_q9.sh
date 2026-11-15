#!/bin/bash
# Reordered evening queue: (1) finish the three mild GLA twins already running (inference only), (2) three SHORT production specialists of the nets of RT117
# (mirrored s197 on r2 and r1, gate partner PW5CT4F_s96 on r0) for the package "record + specialists on every regime", (3) the strong GLA twins on r2 / r1 / r0.  Never more than 3 trainings.
. /workspace/cx/fx_pspec_lib.sh
LOG=logs/fx_spec.log; st() { echo "$1 $(date -u +%FT%TZ)" >> $LOG; }
sleep 5; while [ "$(ntr)" -gt 0 ]; do sleep 10; done
for n in SPG4_r2 SPG4_r1 SPG4_r0; do
  if grep -q "^DONE" logs/$n.log && [ -s runs_x/$n.pt ]; then $PY fx_infer_hold.py $n=runs_x/$n.pt >> $LOG 2>&1; $PY infer_w5.py $n runs_x/$n.pt amp >> $LOG 2>&1; st "SPEC_OK $n"; else st "SPEC_FAIL $n"; fi; done &
D=audit_wl5/agyF; MIR="--mirror exact --pmirror 0.5 --mirreg 1,2,3"; RG80=rglru-H192-k4-c1536-g80
pst PSPECC_START
( pspec PW5CT6MF_s197_r2 $D/PW5CT6MF_s197.pt 2 $RG80 197 2.0 $MIR ) &
sleep 30
( pspec PW5CT6MF_s197_r1 $D/PW5CT6MF_s197.pt 1 $RG80 197 3.0 $MIR ) &
sleep 30
( pspec PW5CT4F_s96_r0 $D/PW5CT4F_s96.pt 0 $RG80 96 3.0 --mirror "" ) &
wait
pst PSPECC_DONE
T4=/workspace/tch_oof/ct4/train_tchCT4.npy; GLA=gla-H6-k8-d32-c1536-g60
ft() { n=$1; r=$2; ep=$3; lr=$4
  $PY -u agy_exp/train_wlob5.py --name $n --outdir /workspace/cx/runs_x --cell $GLA --layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 --kd 30 --kdreg 1.0,0.75,0.75,2.0 --save_all_evals 0 --mirror "" --odrop 0.03 --ema 0.98 --epochs $ep --lr $lr --wd 0.01 --addvalid "" --vrep 0 --subset data/fit_r$r.npy --teacher $T4 --init audit_wl5/STW5GCT4N_s197.pt --seed 197 --evals 1 > logs/$n.log 2>&1
  if grep -q "^DONE" logs/$n.log && [ -s runs_x/$n.pt ]; then $PY fx_infer_hold.py $n=runs_x/$n.pt >> $LOG 2>&1; $PY infer_w5.py $n runs_x/$n.pt amp >> $LOG 2>&1; st "SPEC_OK $n"; else st "SPEC_FAIL $n"; fi; }
( ft SPG4_r2b 2 4.0 0.0004 ) &
sleep 40
( ft SPG4_r1b 1 5.0 0.0004 ) &
sleep 40
( ft SPG4_r0b 0 5.0 0.0004 ) &
wait
st SPEC7_DONE
