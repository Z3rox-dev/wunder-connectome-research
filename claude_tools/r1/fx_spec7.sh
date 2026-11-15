#!/bin/bash
# GLA regime specialists OUTSIDE r3 (twins from STW5GCT4N_s197): on r3 the GLA gained +20 from specialisation (RG +15); does a specialised GLA beat / pair better than the RG specialists on r2, r1, r0?
# mild (2-3 epochs, lr 2e-4) and strong (4-5 epochs, lr 4e-4).  Three fixed lanes, started after the production queue fx_pspecB2 has finished.
cd /workspace/cx; PY=/venv/main/bin/python
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=4 CX_EVAL_BS=12 CX_NOPIN=1 CX_FASTSCAN=1
LOG=logs/fx_spec.log; st() { echo "$1 $(date -u +%FT%TZ)" >> $LOG; }
for i in $(seq 1 720); do grep -q "PSPECB2_DONE" logs/fx_pspec.log && break; sleep 20; done
T4=/workspace/tch_oof/ct4/train_tchCT4.npy; GLA=gla-H6-k8-d32-c1536-g60
ft() { n=$1; r=$2; ep=$3; lr=$4
  $PY -u agy_exp/train_wlob5.py --name $n --outdir /workspace/cx/runs_x --cell $GLA --layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 --kd 30 --kdreg 1.0,0.75,0.75,2.0 --save_all_evals 0 --mirror "" --odrop 0.03 --ema 0.98 --epochs $ep --lr $lr --wd 0.01 --addvalid "" --vrep 0 --subset data/fit_r$r.npy --teacher $T4 --init audit_wl5/STW5GCT4N_s197.pt --seed 197 --evals 1 > logs/$n.log 2>&1
  if grep -q "^DONE" logs/$n.log && [ -s runs_x/$n.pt ]; then $PY fx_infer_hold.py $n=runs_x/$n.pt >> $LOG 2>&1; $PY infer_w5.py $n runs_x/$n.pt amp >> $LOG 2>&1; st "SPEC_OK $n"; else st "SPEC_FAIL $n"; fi; }
st SPEC7_START
( ft SPG4_r2 2 2.0 0.0002; ft SPG4_r2b 2 4.0 0.0004 ) &
sleep 40
( ft SPG4_r1 1 3.0 0.0002; ft SPG4_r1b 1 5.0 0.0004 ) &
sleep 40
( ft SPG4_r0 0 3.0 0.0002; ft SPG4_r0b 0 5.0 0.0004 ) &
wait
st SPEC7_DONE
