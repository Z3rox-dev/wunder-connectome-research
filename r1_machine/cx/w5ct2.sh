#!/bin/bash
# r1 (session Fable), 11-13: WorldLOB5 production students distilled from the second-generation teacher CT2, agy's exact Wave-5 recipes
# (run_wave5_main.sh / run_wave5_s2.sh), so that they differ from agy's PW5CT* students only by the teacher.
#   slot A (after CT2S_A_END): PW5CT2M_s96  -> PW5CT2MF_s96   (WorldLOB5 RG-LRU g80 mirrored: r1/r2 student)
#   slot B (after CT2S_B_END): PW5CT2_s197  -> PW5CT2F_s197   (WorldLOB5 RG-LRU g60 not mirrored: r3 student)
# Together with slot C of night_ct2_students2.sh this keeps at most 3 trainings on the GPU.
cd /workspace/cx
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=4 CX_EVAL_BS=16 CX_NOPIN=1 CX_FASTSCAN=1
PY=/venv/main/bin/python; OUTP=/workspace/cx/runs_p; ST=/workspace/cx/logs/fb_status.txt
T=/dev/shm/tch/train_tchCT2.npy; TF=/dev/shm/tch/train_tchCT2F.npy
[ -s $T ] && [ -e $TF ] && [ -s /dev/shm/tch/valid_tchCT2.npy ] && [ -s /dev/shm/tch/valid_tchCT2F.npy ] || { echo "W5CT2_FAIL missing teacher files $(date -u +%FT%TZ)" >> $ST; exit 1; }
run() { n=$1; shift; for try in 1 2 3; do grep -q "^DONE" logs/$n.log 2>/dev/null && [ -s $OUTP/$n.pt ] && return 0; "$@" > logs/$n.log 2>&1; grep -q "^DONE" logs/$n.log && [ -s $OUTP/$n.pt ] && return 0; echo "$n try $try failed $(date -u +%FT%TZ)" >> $ST; sleep 5; done; return 1; }
waitfor() { until grep -q "^$1" $ST 2>/dev/null; do grep -q -E '^(CT2_FAIL|CT2S_FAIL)' $ST 2>/dev/null && return 1; sleep 20; done; return 0; }
W5="--layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 --kd 30 --kdreg 1.0,0.75,0.75,2.0 --save_all_evals 0"
MIR="--mirror exact --pmirror 0.5 --mirreg 1,2,3"
echo "W5CT2_WAIT $(date -u +%FT%TZ)" >> $ST
( waitfor CT2S_A_END || exit 1
  echo "W5CT2_A_START $(date -u +%FT%TZ)" >> $ST
  run PW5CT2M_s96 $PY -u agy_exp/train_wlob5.py --name PW5CT2M_s96 --outdir $OUTP --cell rglru-H192-k4-c1536-g80 $W5 $MIR --odrop 0.04 --ema 0.995 --epochs 8.0 --wd 0.015 --addvalid all --vrep 3 --subset data/subset_all.npy --teacher $T --seed 96 --evals 1 \
    && run PW5CT2MF_s96 $PY -u agy_exp/train_wlob5.py --name PW5CT2MF_s96 --outdir $OUTP --cell rglru-H192-k4-c1536-g80 $W5 $MIR --odrop 0.03 --ema 0.98 --epochs 3.0 --lr 0.0002 --wd 0.01 --addvalid v1 --vrep 1 --validonly all --teacher $TF --init $OUTP/PW5CT2M_s96.pt --seed 96 --evals 1
  echo "W5CT2_A_END $(date -u +%FT%TZ)" >> $ST ) &
( waitfor CT2S_B_END || exit 1
  sleep 45
  echo "W5CT2_B_START $(date -u +%FT%TZ)" >> $ST
  run PW5CT2_s197 $PY -u agy_exp/train_wlob5.py --name PW5CT2_s197 --outdir $OUTP --cell rglru-H192-k4-c1536-g60 $W5 --mirror "" --odrop 0.04 --ema 0.995 --epochs 8.0 --wd 0.015 --addvalid all --vrep 3 --subset data/subset_all.npy --teacher $T --seed 197 --evals 1 \
    && run PW5CT2F_s197 $PY -u agy_exp/train_wlob5.py --name PW5CT2F_s197 --outdir $OUTP --cell rglru-H192-k4-c1536-g60 $W5 --mirror "" --odrop 0.03 --ema 0.98 --epochs 3.0 --lr 0.0002 --wd 0.01 --addvalid v1 --vrep 1 --validonly all --teacher $TF --init $OUTP/PW5CT2_s197.pt --seed 197 --evals 1
  echo "W5CT2_B_END $(date -u +%FT%TZ)" >> $ST ) &
wait
ok=1; for n in PW5CT2MF_s96 PW5CT2F_s197; do grep -q "^DONE" logs/$n.log 2>/dev/null && [ -s $OUTP/$n.pt ] || ok=0; done
[ $ok = 1 ] && echo "W5CT2_DONE $(date -u +%FT%TZ)" >> $ST || echo "W5CT2_FAIL students $(date -u +%FT%TZ)" >> $ST
