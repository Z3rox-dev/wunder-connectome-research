#!/bin/bash
set -e
cd /workspace/cx
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NT=4
export CX_EVAL_BS=16
PY=/workspace/cx_lit_dae_nov09_env/bin/python
OUT=/dev/shm/agy_r2

rm -f ${OUT}/WAVE3_PW3_S2_DONE ${OUT}/WAVE3_MIX_S2_DONE ${OUT}/valid_tchMQU0F.npy

for f in WL3HZP_s96 WL3HZP_s197 WL3HZP_s300 LWLOB2R_s96 LWLOB2R_s197 LWLOB2M_s96; do
  [ -s ${OUT}/${f}.pt ] || { echo "MISSING ${OUT}/${f}.pt"; exit 1; }
done

echo "=== [1/3] SPLICING FAR TEACHERS MQU0 + MQU0B ($(date -u +%H:%M:%SZ)) ==="
$PY - << 'PYEOF'
import numpy as np
D = "/workspace/cx/data/"
S = "/dev/shm/"
OUT = "/dev/shm/agy_r2/"
UN = np.array([0.125, 0.241, 0.469, 0.657], np.float32)
for tag in ("train", "valid"):
    r = np.argmin(np.abs(np.load(D + f"{tag}_unit.npy")[:, None] - UN[None]), 1)
    mqs = np.load(S + f"{tag}_tchMQS.npy", mmap_mode="r")
    mqt = np.load(S + f"{tag}_tchMQT.npy", mmap_mode="r")
    b12 = np.load(S + f"{tag}_tchMQ3B.npy", mmap_mode="r")
    b16 = np.load(S + f"{tag}_tchMQ3PB.npy", mmap_mode="r")
    assert mqs.shape == mqt.shape == b12.shape == b16.shape
    oa = np.lib.format.open_memmap(OUT + f"{tag}_tchMQU0.npy", mode="w+", dtype=np.float16, shape=mqs.shape)
    ob = np.lib.format.open_memmap(OUT + f"{tag}_tchMQU0B.npy", mode="w+", dtype=np.float16, shape=mqs.shape)
    for i in range(0, len(r), 256):
        j = slice(i, min(i + 256, len(r)))
        a_blk = 0.5 * (np.asarray(mqs[j], np.float32) + np.asarray(mqt[j], np.float32))
        b_blk = 0.5 * (np.asarray(b12[j], np.float32) + np.asarray(b16[j], np.float32))
        ob[j] = b_blk.astype(np.float16)
        m3 = (r[j] == 3)
        a_blk[m3] = b_blk[m3]
        oa[j] = a_blk.astype(np.float16)
    oa.flush()
    ob.flush()
    print(f"{tag} MQU0 + MQU0B ready: shape={oa.shape} r3_count={int((r==3).sum())}", flush=True)
PYEOF
df -h /dev/shm

echo "=== [2/3] MIXING FULL-DATA GRAND SUPER-TEACHERS SUPA + SUPB ($(date -u +%H:%M:%SZ)) ==="
$PY -u /workspace/cx/agy_exp/mix_super_v3.py \
  --mode all --outs SUPA,SUPB --fars MQU0,MQU0B --outdir ${OUT} --bs 32 \
  --alphas "0.30,0.65,0.70,0.65;0.25,0.60,0.65,0.60" \
  --members WL3HZP_s96,WL3HZP_s197,WL3HZP_s300,LWLOB2R_s96,LWLOB2R_s197,LWLOB2M_s96 \
  --weights 3,3,3,2.25,2.25,1.5 \
  --mirtch 1 --mirreg 1,2,3 \
  > ${OUT}/mix_SUPAB.log 2>&1

grep -q "MIX_SUPER_V3_DONE" ${OUT}/mix_SUPAB.log
cat ${OUT}/mix_SUPAB.log
rm -f ${OUT}/train_tchMQU0.npy ${OUT}/valid_tchMQU0.npy ${OUT}/train_tchMQU0B.npy ${OUT}/valid_tchMQU0B.npy
for f in train_tchSUPA valid_tchSUPA train_tchSUPB valid_tchSUPB; do
  [ -s ${OUT}/${f}.npy ] || { echo "MISSING ${OUT}/${f}.npy"; exit 1; }
done
touch ${OUT}/WAVE3_MIX_S2_DONE
df -h /dev/shm

echo "=== [3/3] DISTILLING 3x UNMIRRORED WORLDLOB3-HZ STUDENTS PW3A_s{96,197} + PW3B_s300 ($(date -u +%H:%M:%SZ)) ==="
run_pw3() {
  local nm=$1
  local tch=$2
  local s=$3
  $PY -u /workspace/cx/agy_exp/train_wlob3.py \
    --name ${nm} --outdir ${OUT} \
    --cell rglru-H192-k4-c1536 --layers 3 --hid 192 --s_hid 48 --inst_hid 128 \
    --um_var 3 --hzt 5,20 --hzg 0.25 --hzm 0.5 --tdb 1.0 \
    --odrop 0.04 --ema 0.995 --epochs 8.0 --wd 0.015 \
    --addvalid all --vrep 3 --subset data/subset_all.npy \
    --teacher ${OUT}/train_tch${tch}.npy --kd 30 --kdreg 1.0,0.75,0.75,2.0 \
    --evals 1 --save_all_evals 0 --seed ${s} \
    > ${OUT}/${nm}.log 2>&1 || \
  $PY -u /workspace/cx/agy_exp/train_wlob3.py \
    --name ${nm} --outdir ${OUT} \
    --cell rglru-H192-k4-c1536 --layers 3 --hid 192 --s_hid 48 --inst_hid 128 \
    --um_var 3 --hzt 5,20 --hzg 0.25 --hzm 0.5 --tdb 1.0 \
    --odrop 0.04 --ema 0.995 --epochs 8.0 --wd 0.015 \
    --addvalid all --vrep 3 --subset data/subset_all.npy \
    --teacher ${OUT}/train_tch${tch}.npy --kd 30 --kdreg 1.0,0.75,0.75,2.0 \
    --evals 1 --save_all_evals 0 --seed ${s} \
    > ${OUT}/${nm}.log 2>&1
}

PIDS=()
run_pw3 PW3A_s96 SUPA 96 &
PIDS+=($!)
echo "Launched PW3A_s96 pid=$!"
sleep 35

run_pw3 PW3A_s197 SUPA 197 &
PIDS+=($!)
echo "Launched PW3A_s197 pid=$!"
sleep 35

run_pw3 PW3B_s300 SUPB 300 &
PIDS+=($!)
echo "Launched PW3B_s300 pid=$!"

FAIL=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || FAIL=1
done

for nm in PW3A_s96 PW3A_s197 PW3B_s300; do
  [ -s ${OUT}/${nm}.pt ] || FAIL=1
done

if [ "$FAIL" -ne 0 ]; then
  echo "WAVE3 PW3 FAILED ON S2 at $(date -u +%H:%M:%SZ)"
  exit 1
fi

touch ${OUT}/WAVE3_PW3_S2_DONE
echo "ALL WAVE3 PW3 STUDENTS FINISHED ON S2 at $(date -u +%H:%M:%SZ)"
ls -lh ${OUT}/PW3*.pt
