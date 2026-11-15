#!/bin/bash
# Day queue 11 (11-15): lock-aware twin queue (never more than 3 trainings on the box).  usage: fx_d11.sh "JOBS"
#  r2s  SPC4M_r2_s1000   r2 strong (4 ep, lr 4e-4) kd 1000          r1s  SPC4M_r1_s1000   r1 strong kd 1000
#  r0e  SPC4_r0_s1000e8  r0 partner 8 ep, lr 4e-4, kd 1000          mg   SPMA15_r0_kd1000s / SPMA25_r0_kd1000s  minGRU r0 fine-tune 8 ep, lr 4e-4, kd 1000
#  t8 / t4  SPV_kd1000_t8 / _t4  RG r3 strong kd 1000 with teacher CT8 / CT4          r2m  SPC4M_r2_kd1000 (mild)      u1s  SPC4_r1_s1000 (unmirrored r1 specialist, strong)
cd /workspace/cx; PY=/venv/main/bin/python
LOG=logs/fx_spec.log; st() { echo "$1 $(date -u +%FT%TZ)" >> $LOG; }
ntr() { ps -eo args | grep -E "^/venv/main/bin/python (-u )?(agy_exp/train_wlob5(_vr|_vr2)?.py|train.py) --name" | wc -l; }
LOCK=/tmp/fx_slot.lock
waitslot() { while true; do exec 9>$LOCK; flock 9; if [ "$(ntr)" -lt 3 ]; then return; fi; flock -u 9; sleep 10; done; }
WT="--layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 --kdreg 1.0,0.75,0.75,2.0 --save_all_evals 0"
RG80=rglru-H192-k4-c1536-g80; T6=/workspace/tch_oof/ct6/train_tchCT6.npy; T4=/workspace/tch_oof/ct4/train_tchCT4.npy; MIR="--mirror exact --pmirror 0.5 --mirreg 1,2,3"
tw() { n=$1; init=$2; r=$3; tch=$4; ep=$5; lr=$6; shift 6
  waitslot
  ( export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=4 CX_EVAL_BS=12 CX_NOPIN=1 CX_FASTSCAN=1
    $PY -u agy_exp/train_wlob5.py --name $n --outdir /workspace/cx/runs_x --cell $RG80 $WT "$@" --kd 1000 --odrop 0.03 --ema 0.98 --epochs $ep --lr $lr --wd 0.01 --addvalid "" --vrep 0 --subset data/fit_r$r.npy --teacher $tch --init $init --seed 96 --evals 1 > logs/$n.log 2>&1 ) 9>&- &
  sleep 20; flock -u 9; wait
  if grep -q "^DONE" logs/$n.log && [ -s runs_x/$n.pt ]; then ( export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=4 CX_EVAL_BS=12 CX_NOPIN=1 CX_FASTSCAN=1; $PY fx_infer_hold.py $n=runs_x/$n.pt >> $LOG 2>&1; $PY infer_w5.py $n runs_x/$n.pt amp >> $LOG 2>&1; $PY infer_w5_v1.py $n runs_x/$n.pt >> $LOG 2>&1 ); st "SPEC_OK $n"; else st "SPEC_FAIL $n"; fi; }
mg() { n=$1; base=$2; tick=$3; nb=$4
  waitslot
  ( export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=4 CX_EVAL_BS=16 WLOB_STALE2=0 CX_QTD=1 CX_FASTSCAN=1; unset CX_NOPIN
    $PY train.py --name $n --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --maskfloor 0.1 --dist 1.0 --unmix 1 --sside 48 --hier 128 --kdreg 0.5,0.5,0.5,2 --compile 1 --fast 1 --graph 1 --kd 1000 --epochs 8 --lr 0.0004 --subset data/fit_r0.npy --evals 1 --seed 7 --teacher $T4 --tick $tick --nb $nb --init $base > logs/$n.log 2>&1 ) 9>&- &
  sleep 20; flock -u 9; wait
  if grep -q "^DONE" logs/$n.log && [ -s runs/$n.pt ]; then ( export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=4 CX_EVAL_BS=16 WLOB_STALE2=0 CX_QTD=1 CX_FASTSCAN=1; unset CX_NOPIN; $PY fx_infer_hold.py $n=runs/$n.pt >> $LOG 2>&1; $PY infer_valid.py $n=runs/$n.pt >> $LOG 2>&1 ); st "SPEC_OK $n"; else st "SPEC_FAIL $n"; fi; }
st "D11_START [$1]"
for j in $1; do case $j in
  r2s) tw SPC4M_r2_s1000 runs_x/STW5CT4MN_s96.pt 2 $T4 4.0 0.0004 $MIR;;
  r2m) tw SPC4M_r2_kd1000 runs_x/STW5CT4MN_s96.pt 2 $T4 2.0 0.0002 $MIR;;
  r1s) tw SPC4M_r1_s1000 runs_x/STW5CT4MN_s96.pt 1 $T4 4.0 0.0004 $MIR;;
  u1s) tw SPC4_r1_s1000 audit_wl5/STW5CT4N_s96.pt 1 $T4 4.0 0.0004 --mirror "";;
  r0e) tw SPC4_r0_s1000e8 audit_wl5/STW5CT4N_s96.pt 0 $T4 8.0 0.0004 --mirror "";;
  mg)  mg SPMA15_r0_kd1000s runs/MA15CT4N_s96_last.pt 3 15; mg SPMA25_r0_kd1000s runs/MA25CT4N_s197_last.pt 1 25;;
  t8)  tw SPV_kd1000_t8 runs_x/STW5C6N_s96.pt 3 /workspace/tch_oof/ct8/train_tchCT8.npy 4.0 0.0004 --mirror "";;
  t4)  tw SPV_kd1000_t4 runs_x/STW5C6N_s96.pt 3 $T4 4.0 0.0004 --mirror "";;
esac; done
st "D11_DONE [$1]"
