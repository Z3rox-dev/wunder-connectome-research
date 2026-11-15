#!/bin/bash
# r1 (session Fable), 11-13: production students of the second-generation teacher CT2 for a COMPLETE package in the RT100r layout, with agy's / Claude-1's exact recipes
# (so that the package differs from RT100r only by the teacher).  At most 3 trainings at a time.
#   slot A: MA15CT2_s96  -> MA15CT2F_s96   (r0 minGRU)            then  PW4CT2_s197 -> PW4CT2F_s197     (WorldLOB4 RG-LRU g60, not mirrored: r3 student 1)
#   slot B: MA25CT2_s197 -> MA25CT2F_s197  (r0 minGRU)            then  PW2CT2_s300 -> PW2CT2F_s300     (WorldLOB2: r3 student 2)
#   slot C: PW4CT2M_s96  -> PW4CT2MF_s96   (WorldLOB4 g80 mirrored: r1/r2 student 1)   then  PW4MCT2M_s197 -> PW4MCT2MF_s197 (WorldLOB4-MinGRU mirrored: r1/r2 student 2)
cd /workspace/cx
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=4 CX_EVAL_BS=16 CX_FASTSCAN=1 WLOB_STALE2=0
PY=/venv/main/bin/python; OUTP=/workspace/cx/runs_p; ST=/workspace/cx/logs/fb_status.txt
until grep -q '^CT2_READY' $ST 2>/dev/null; do grep -q '^CT2_FAIL' $ST 2>/dev/null && exit 1; sleep 30; done
T=/dev/shm/tch/train_tchCT2.npy; TF=/dev/shm/tch/train_tchCT2F.npy
[ -s $T ] && [ -s /dev/shm/tch/valid_tchCT2.npy ] && [ -s /dev/shm/tch/valid_tchCT2F.npy ] || { echo "CT2S_FAIL missing teacher files $(date -u +%FT%TZ)" >> $ST; exit 1; }
rm -f $TF; ln -sfn $T $TF      # the F step reads only the valid teacher (valid_tchCT2F.npy); the train file must merely exist with the right shape
echo "CT2S_START $(date -u +%FT%TZ)" >> $ST
run() { n=$1; shift; for try in 1 2 3; do grep -q "^DONE" logs/$n.log 2>/dev/null && return 0; "$@" > logs/$n.log 2>&1; grep -q "^DONE" logs/$n.log && return 0; echo "$n try $try failed $(date -u +%FT%TZ)" >> $ST; sleep 5; done; return 1; }
C="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --maskfloor 0.1 --kd 30 --dist 1.0 --unmix 1 --sside 48 --hier 128 --kdreg 0.5,0.5,0.5,2 --compile 1 --fast 1 --graph 1"
W4="--layers 3 --hid 192 --s_hid 48 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 0.25 --hzm 0.5 --tdb 1.0 --kd 30 --kdreg 1.0,0.75,0.75,2.0 --save_all_evals 0"
MIR="--mirror exact --pmirror 0.5 --mirreg 1,2,3"
W2="--kd 30 --kdreg 1.0,0.75,0.75,2.0"
( ( export CX_QTD=1; run MA15CT2_s96 $PY train.py --name MA15CT2_s96 $C --epochs 14 --lr 0.001 --addvalid all --vrep 3 --subset data/subset_all.npy --evals 2 --teacher $T --tick 3 --nb 15 --seed 96 \
    && run MA15CT2F_s96 $PY train.py --name MA15CT2F_s96 $C --epochs 3 --lr 0.0002 --validonly all --vrep 1 --evals 1 --seed 7 --teacher $TF --tick 3 --nb 15 --init runs/MA15CT2_s96_last.pt )
  echo "CT2S_A1_END $(date -u +%FT%TZ)" >> $ST
  run PW4CT2_s197 $PY -m agy_exp.train_wlob4 --name PW4CT2_s197 --outdir $OUTP --cell rglru-H192-k4-c1536-g60 $W4 --mirror "" --odrop 0.04 --ema 0.995 --epochs 8.0 --wd 0.015 --addvalid all --vrep 3 --subset data/subset_all.npy --teacher $T --seed 197 --evals 1 \
    && run PW4CT2F_s197 $PY -m agy_exp.train_wlob4 --name PW4CT2F_s197 --outdir $OUTP --cell rglru-H192-k4-c1536-g60 $W4 --mirror "" --odrop 0.03 --ema 0.98 --epochs 3.0 --lr 0.0002 --wd 0.01 --addvalid v1 --vrep 1 --validonly all --teacher $TF --init $OUTP/PW4CT2_s197.pt --seed 197 --evals 1
  echo "CT2S_A_END $(date -u +%FT%TZ)" >> $ST ) &
sleep 60
( ( export CX_QTD=1; run MA25CT2_s197 $PY train.py --name MA25CT2_s197 $C --epochs 14 --lr 0.001 --addvalid all --vrep 3 --subset data/subset_all.npy --evals 2 --teacher $T --tick 1 --nb 25 --seed 197 \
    && run MA25CT2F_s197 $PY train.py --name MA25CT2F_s197 $C --epochs 3 --lr 0.0002 --validonly all --vrep 1 --evals 1 --seed 7 --teacher $TF --tick 1 --nb 25 --init runs/MA25CT2_s197_last.pt )
  echo "CT2S_B1_END $(date -u +%FT%TZ)" >> $ST
  run PW2CT2_s300 $PY agy_exp/train_wlob2.py --name PW2CT2_s300 --outdir $OUTP --odrop 0.04 --epochs 9.5 --wd 0.015 --addvalid all --vrep 3 --subset data/subset_all.npy --teacher $T $W2 --seed 300 --evals 2 \
    && run PW2CT2F_s300 $PY agy_exp/train_wlob2.py --name PW2CT2F_s300 --outdir $OUTP --odrop 0.03 --ema 0.98 --epochs 3 --lr 0.0002 --wd 0.01 --addvalid v1 --vrep 1 --validonly all --teacher $TF $W2 --init $OUTP/PW2CT2_s300.pt --seed 300 --evals 1
  echo "CT2S_B_END $(date -u +%FT%TZ)" >> $ST ) &
sleep 60
( run PW4CT2M_s96 $PY -m agy_exp.train_wlob4 --name PW4CT2M_s96 --outdir $OUTP --cell rglru-H192-k4-c1536-g80 $W4 $MIR --odrop 0.04 --ema 0.995 --epochs 8.0 --wd 0.015 --addvalid all --vrep 3 --subset data/subset_all.npy --teacher $T --seed 96 --evals 1 \
    && run PW4CT2MF_s96 $PY -m agy_exp.train_wlob4 --name PW4CT2MF_s96 --outdir $OUTP --cell rglru-H192-k4-c1536-g80 $W4 $MIR --odrop 0.03 --ema 0.98 --epochs 3.0 --lr 0.0002 --wd 0.01 --addvalid v1 --vrep 1 --validonly all --teacher $TF --init $OUTP/PW4CT2M_s96.pt --seed 96 --evals 1
  echo "CT2S_C1_END $(date -u +%FT%TZ)" >> $ST
  run PW4MCT2M_s197 $PY -m agy_exp.train_wlob4 --name PW4MCT2M_s197 --outdir $OUTP --cell mingru-H192-k4-c1536 $W4 $MIR --odrop 0.04 --ema 0.995 --epochs 8.5 --wd 0.015 --addvalid all --vrep 3 --subset data/subset_all.npy --teacher $T --seed 197 --evals 1 \
    && run PW4MCT2MF_s197 $PY -m agy_exp.train_wlob4 --name PW4MCT2MF_s197 --outdir $OUTP --cell mingru-H192-k4-c1536 $W4 $MIR --odrop 0.03 --ema 0.98 --epochs 3.0 --lr 0.0002 --wd 0.01 --addvalid v1 --vrep 1 --validonly all --teacher $TF --init $OUTP/PW4MCT2M_s197.pt --seed 197 --evals 1
  echo "CT2S_C_END $(date -u +%FT%TZ)" >> $ST ) &
wait
ok=1; for n in MA15CT2F_s96 MA25CT2F_s197 PW4CT2F_s197 PW2CT2F_s300 PW4CT2MF_s96 PW4MCT2MF_s197; do grep -q "^DONE" logs/$n.log || ok=0; done
[ $ok = 1 ] && echo "CT2S_DONE $(date -u +%FT%TZ)" >> $ST || echo "CT2_FAIL students $(date -u +%FT%TZ)" >> $ST
