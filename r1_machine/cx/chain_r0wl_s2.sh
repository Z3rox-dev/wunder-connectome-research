#!/bin/bash
# 11-12 sera (sessione Claude): studenti WorldLOB per r0 con il MAESTRO VECCHIO (senza membri WLOB): il crollo nelle quiete di r0 veniva dal maestro.
#  PW3C_s96 = studente WLOB3-HZ di produzione (ricetta PW3A) con maestro MQU0c = 0.5*(MQS+MQT) su tutti i regimi
#  PW2C_s96 = studente WLOB2 di produzione (ricetta PW2R) con lo stesso maestro
#  STW3C_s96 = WLOB3-HZ in-periodo (train + V1x3, maestro TQU) per il giudizio onesto su V2
#  poi passo F (3 epoche su valid, maestro F: r0 da MQAF, altri da MQUF) -> PW3CF_s96, PW2CF_s96
cd /workspace/cx
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=4 CX_EVAL_BS=16
PY=/workspace/cx_lit_dae_nov09_env/bin/python
OUT=/dev/shm/cl_r; mkdir -p $OUT
ST=logs/night_s2.status
echo "R0WL_START $(date -u +%FT%TZ)" >> $ST
$PY - <<'PYEOF' || { echo "R0WL_FAIL splice $(date -u +%FT%TZ)" >> logs/night_s2.status; exit 1; }
import numpy as np, os
S = "/dev/shm/"; O = "/dev/shm/cl_r/"; UN = np.array([0.125, 0.241, 0.469, 0.657], np.float32)
for tag in ("train", "valid"):
    a = np.load(S + f"{tag}_tchMQS.npy", mmap_mode="r"); b = np.load(S + f"{tag}_tchMQT.npy", mmap_mode="r"); assert a.shape == b.shape
    o = np.lib.format.open_memmap(O + f"{tag}_tchMQU0c.npy", mode="w+", dtype=np.float16, shape=a.shape)
    for i in range(0, len(a), 256): o[i:i + 256] = (0.5 * (np.asarray(a[i:i + 256], np.float32) + np.asarray(b[i:i + 256], np.float32))).astype(np.float16)
    o.flush(); print(tag, "MQU0c", o.shape, flush=True)
r = np.argmin(np.abs(np.load("/workspace/cx/data/valid_unit.npy")[:, None] - UN[None]), 1)
fa = np.load(S + "valid_tchMQAF.npy", mmap_mode="r"); fu = np.load(S + "valid_tchMQUF.npy", mmap_mode="r")
o = np.lib.format.open_memmap(O + "valid_tchMQUAF.npy", mode="w+", dtype=np.float16, shape=fu.shape)
for i in range(0, len(r), 256):
    blk = np.asarray(fu[i:i + 256]).copy(); m = r[i:i + 256] == 0; blk[m] = np.asarray(fa[i:i + 256])[m]; o[i:i + 256] = blk
o.flush(); np.save(O + "train_tchMQUAF.npy", np.zeros(1, np.float16)); print("F teacher MQUAF ready, r0 seqs", int((r == 0).sum()), flush=True)
PYEOF
run() {  # name, command...
  n=$1; shift
  for try in 1 2 3; do
    grep -q "^DONE" logs/$n.log 2>/dev/null && return 0
    "$@" > logs/$n.log 2>&1
    grep -q "^DONE" logs/$n.log && return 0
    echo "$n try $try failed $(date -u +%FT%TZ)" >> $ST
  done
  return 1
}
W3="--cell rglru-H192-k4-c1536 --um_var 3 --hz 3 --hzt 5,20 --hzg 0.25 --hzm 0.5 --tdb 1.0 --kd 30 --kdreg 1.0,0.75,0.75,2.0 --save_all_evals 0"
( run PW3C_s96 $PY agy_exp/train_wlob3.py --name PW3C_s96 --outdir $OUT $W3 --odrop 0.04 --epochs 8 --wd 0.015 --addvalid all --vrep 3 --subset data/subset_all.npy --teacher $OUT/train_tchMQU0c.npy --seed 96 --evals 1 \
  && run PW3CF_s96 $PY agy_exp/train_wlob3.py --name PW3CF_s96 --outdir $OUT $W3 --odrop 0.03 --ema 0.98 --epochs 3 --lr 0.0002 --wd 0.01 --addvalid v1 --vrep 1 --validonly all --teacher $OUT/train_tchMQUAF.npy --init $OUT/PW3C_s96.pt --seed 96 --evals 1 ) &
sleep 45
( run PW2C_s96 $PY agy_exp/train_wlob2.py --name PW2C_s96 --outdir $OUT --odrop 0.04 --epochs 9.5 --wd 0.015 --addvalid all --vrep 3 --subset data/subset_all.npy --teacher $OUT/train_tchMQU0c.npy --kd 30 --kdreg 1.0,0.75,0.75,2.0 --seed 96 --evals 2 \
  && run PW2CF_s96 $PY agy_exp/train_wlob2.py --name PW2CF_s96 --outdir $OUT --odrop 0.03 --ema 0.98 --epochs 3 --lr 0.0002 --wd 0.01 --addvalid v1 --vrep 1 --validonly all --teacher $OUT/train_tchMQUAF.npy --kd 30 --kdreg 1.0,0.75,0.75,2.0 --init $OUT/PW2C_s96.pt --seed 96 --evals 1 ) &
sleep 45
( run STW3C_s96 $PY agy_exp/train_wlob3.py --name STW3C_s96 --outdir $OUT $W3 --odrop 0.04 --epochs 8 --wd 0.015 --addvalid v1 --vrep 3 --teacher /dev/shm/train_tchTQU.npy --seed 96 --evals 4 ) &
wait
ok=1; for n in PW3CF_s96 PW2CF_s96 STW3C_s96; do grep -q "^DONE" logs/$n.log || ok=0; done
[ $ok = 1 ] && echo "R0WL_DONE $(date -u +%FT%TZ)" >> $ST || echo "R0WL_FAIL $(date -u +%FT%TZ)" >> $ST
