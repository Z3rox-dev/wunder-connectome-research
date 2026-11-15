#!/bin/bash
# r1 (session Fable), 11-13: the rest of the CT3 fast track after the members (ct3m.sh): teacher files, students, package.  Every step waits on status lines in logs/fb_status.txt.
#   1. production teacher  (after WL5P_s96 + WL5P_s197):  CT3 = CT2 + share * mean(WL5P) on train + valid            -> CT3_READY
#   2. honest F teacher    (after WL5V2_s96 + WL5V2_s197): cross-fit WL5 on valid, full honest table, CT3F             -> CT3F_READY
#   3. students (agy's Wave-5 recipes; only the teacher differs from PW5CT*):
#        slot A: PW5CT3M_s96 -> PW5CT3MF_s96   WorldLOB5 RG-LRU g80 mirrored      (r1/r2)
#        slot C: PW5CT3_s197 -> PW5CT3F_s197   WorldLOB5 RG-LRU g60 not mirrored  (r3)
#        slot B (after CT3F_READY): MA15CT3_s96 -> F, MA25CT3_s197 -> F           minGRU (r0), Claude-1's recipes as for CT2
#   4. package RT104s (fast layout, patched wlob5_c.c) + 6-gate verification                                            -> RT104S_READY
# share of the WorldLOB5 members: fresh cells (< 300 rows since the last i0 quote change) 0.5,0.6,0.6,0.4 per regime, quiet cells 0  (early honest table, logs/ct3_half_score.log)
# Never more than 3 trainings on the GPU: slot B's training (WL5V2_s96) ends before the r0 students start; predictions run next to at most 2 trainings.
cd /workspace/cx
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=4 CX_EVAL_BS=12 CX_NOPIN=1 CX_FASTSCAN=1
PY=/venv/main/bin/python; OUTP=/workspace/cx/runs_p; ST=/workspace/cx/logs/fb_status.txt
CSH=${CT3_C:-0.5,0.6,0.6,0.4,0,0,0,0}; export CT3_SEEDS=96,197
T=/dev/shm/tch/train_tchCT3.npy; TF=/dev/shm/tch/train_tchCT3F.npy
st() { echo "$1 $(date -u +%FT%TZ)" >> $ST; }
waitfor() { until grep -q "^$1" $ST 2>/dev/null; do grep -q -E "^(CT3T_FAIL|CT3_STOP)" $ST 2>/dev/null && return 1; sleep 20; done; return 0; }
done_p() { grep -q "^DONE" logs/$1.log 2>/dev/null && [ -s $OUTP/$1.pt ]; }
run() { n=$1; shift; for try in 1 2 3; do done_p $n && return 0; "$@" > logs/$n.log 2>&1; done_p $n && return 0; st "$n try $try failed"; sleep 5; done; return 1; }
runm() { n=$1; shift; for try in 1 2 3; do grep -q "^DONE" logs/$n.log 2>/dev/null && [ -s runs/$n.pt ] && return 0; "$@" > logs/$n.log 2>&1; grep -q "^DONE" logs/$n.log && [ -s runs/$n.pt ] && return 0; st "$n try $try failed"; sleep 5; done; return 1; }
st "CT3REST_WAIT c=$CSH"

# ---- 1. production teacher
( waitfor CT3M_PA_END && waitfor CT3M_PC_END || exit 1
  done_p WL5P_s96 && done_p WL5P_s197 || { st "CT3T_FAIL production members"; exit 1; }
  $PY -u build_ct3.py predict prod > logs/ct3_prod.log 2>&1
  grep -q "^PREDICT_DONE prod" logs/ct3_prod.log || { st "CT3T_FAIL predict prod"; exit 1; }
  $PY -u build_ct3.py buildprod $CSH > logs/ct3_buildprod.log 2>&1
  grep -q "^CT3_READY" logs/ct3_buildprod.log && [ -s /dev/shm/tch/train_tchCT3.npy ] && [ -s /dev/shm/tch/valid_tchCT3.npy ] && [ -e $TF ] && st "CT3_READY c=$CSH" || { st "CT3T_FAIL build prod"; exit 1; } ) &

# ---- 2. honest F teacher (cross-fit) and the full honest table
( waitfor CT3M_V_END || exit 1
  done_p WL5V2_s197 || { st "CT3T_FAIL cross-fit members"; exit 1; }
  $PY -u build_ct3.py predict xf > logs/ct3_xf.log 2>&1
  grep -q "^PREDICT_DONE xf" logs/ct3_xf.log || { st "CT3T_FAIL predict xf"; exit 1; }
  $PY -u build_ct3.py score > logs/ct3_score.log 2>&1
  $PY -u build_ct3.py buildf $CSH > logs/ct3_buildf.log 2>&1
  grep -q "^CT3F_READY" logs/ct3_buildf.log && [ -s /dev/shm/tch/valid_tchCT3F.npy ] && st "CT3F_READY c=$CSH" || { st "CT3T_FAIL build f"; exit 1; } ) &

# ---- 3. students
W5="--layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 --kd 30 --kdreg 1.0,0.75,0.75,2.0 --save_all_evals 0"
MIR="--mirror exact --pmirror 0.5 --mirreg 1,2,3"
( waitfor CT3_READY || exit 1
  st CT3S_A_START
  run PW5CT3M_s96 $PY -u agy_exp/train_wlob5.py --name PW5CT3M_s96 --outdir $OUTP --cell rglru-H192-k4-c1536-g80 $W5 $MIR --odrop 0.04 --ema 0.995 --epochs 8.0 --wd 0.015 --addvalid all --vrep 3 --subset data/subset_all.npy --teacher $T --seed 96 --evals 1 \
    && waitfor CT3F_READY \
    && run PW5CT3MF_s96 $PY -u agy_exp/train_wlob5.py --name PW5CT3MF_s96 --outdir $OUTP --cell rglru-H192-k4-c1536-g80 $W5 $MIR --odrop 0.03 --ema 0.98 --epochs 3.0 --lr 0.0002 --wd 0.01 --addvalid v1 --vrep 1 --validonly all --teacher $TF --init $OUTP/PW5CT3M_s96.pt --seed 96 --evals 1
  st CT3S_A_END ) &
( waitfor CT3_READY || exit 1
  sleep 45; st CT3S_C_START
  run PW5CT3_s197 $PY -u agy_exp/train_wlob5.py --name PW5CT3_s197 --outdir $OUTP --cell rglru-H192-k4-c1536-g60 $W5 --mirror "" --odrop 0.04 --ema 0.995 --epochs 8.0 --wd 0.015 --addvalid all --vrep 3 --subset data/subset_all.npy --teacher $T --seed 197 --evals 1 \
    && waitfor CT3F_READY \
    && run PW5CT3F_s197 $PY -u agy_exp/train_wlob5.py --name PW5CT3F_s197 --outdir $OUTP --cell rglru-H192-k4-c1536-g60 $W5 --mirror "" --odrop 0.03 --ema 0.98 --epochs 3.0 --lr 0.0002 --wd 0.01 --addvalid v1 --vrep 1 --validonly all --teacher $TF --init $OUTP/PW5CT3_s197.pt --seed 197 --evals 1
  st CT3S_C_END ) &
( waitfor CT3_READY && waitfor CT3F_READY || exit 1
  st CT3S_B_START
  export CX_EVAL_BS=16 WLOB_STALE2=0 CX_QTD=1; unset CX_NOPIN
  C="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --maskfloor 0.1 --kd 30 --dist 1.0 --unmix 1 --sside 48 --hier 128 --kdreg 0.5,0.5,0.5,2 --compile 1 --fast 1 --graph 1"
  runm MA15CT3_s96 $PY train.py --name MA15CT3_s96 $C --epochs 14 --lr 0.001 --addvalid all --vrep 3 --subset data/subset_all.npy --evals 2 --teacher $T --tick 3 --nb 15 --seed 96 \
    && runm MA15CT3F_s96 $PY train.py --name MA15CT3F_s96 $C --epochs 3 --lr 0.0002 --validonly all --vrep 1 --evals 1 --seed 7 --teacher $TF --tick 3 --nb 15 --init runs/MA15CT3_s96_last.pt
  runm MA25CT3_s197 $PY train.py --name MA25CT3_s197 $C --epochs 14 --lr 0.001 --addvalid all --vrep 3 --subset data/subset_all.npy --evals 2 --teacher $T --tick 1 --nb 25 --seed 197 \
    && runm MA25CT3F_s197 $PY train.py --name MA25CT3F_s197 $C --epochs 3 --lr 0.0002 --validonly all --vrep 1 --evals 1 --seed 7 --teacher $TF --tick 1 --nb 25 --init runs/MA25CT3_s197_last.pt
  st CT3S_B_END ) &
wait
done_p PW5CT3MF_s96 && done_p PW5CT3F_s197 || { st "CT3S_FAIL students"; exit 1; }
st CT3S_DONE

# ---- 4. package (r0: the CT3 minGRU students if both are done, otherwise the CT2 ones)
A="runs/MA15CT2F_s96.pt:0.65,0.65,0.65 runs/MA25CT2F_s197.pt:0.35,0.35,0.35"; R0="runs/MA15CT2F_s96.pt:0.65 runs/MA25CT2F_s197.pt:0.35"; R0N=ct2
if grep -q "^DONE" logs/MA15CT3F_s96.log 2>/dev/null && grep -q "^DONE" logs/MA25CT3F_s197.log 2>/dev/null && [ -s runs/MA15CT3F_s96.pt ] && [ -s runs/MA25CT3F_s197.pt ]; then
  A="runs/MA15CT3F_s96.pt:0.65,0.65,0.65 runs/MA25CT3F_s197.pt:0.35,0.35,0.35"; R0="runs/MA15CT3F_s96.pt:0.65 runs/MA25CT3F_s197.pt:0.35"; R0N=ct3; fi
md5sum agy_exp/wlob5_c.c | grep -q "^167187d3f1d1288bb8477e839b570d5b" || { st "RT104S_FAIL kernel is not the patched one"; exit 1; }
./build_w5.sh RT104s_ct3_wlob5_fast_int8 "$A" "runs_p/PW5CT3MF_s96.pt:0.0,1.0,1.0" "runs_p/PW5CT3F_s197.pt:1.0" > logs/build_rt104s.log 2>&1
[ -s /workspace/out/submission_RT104s_ct3_wlob5_fast_int8.zip ] || { st "RT104S_FAIL build"; exit 1; }
st "RT104S_BUILT r0=$R0N"
CX_EVAL_BS=8 OMP_NUM_THREADS=4 $PY agy_exp/verify_w5_sub.py --zip /workspace/out/submission_RT104s_ct3_wlob5_fast_int8.zip --r0_cks $R0 --r12_cks runs_p/PW5CT3MF_s96.pt:1.0,1.0 --r3_cks runs_p/PW5CT3F_s197.pt:1.0 > logs/verify_rt104s.log 2>&1
st "RT104S_READY gates $(grep -c 'GATE . PASS' logs/verify_rt104s.log)/6 r0=$R0N"
