#!/bin/bash
set -e
cd /workspace/cx
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export TORCH_NT=4
export CX_EVAL_BS=16
export CX_NOPIN=1
export CX_FASTSCAN=1

PY=/venv/main/bin/python3
S2="root@3.87.100.167"
SCP="scp -o BatchMode=yes -o StrictHostKeyChecking=no -P 35988"
SSH="ssh -o BatchMode=yes -o StrictHostKeyChecking=no -p 35988"
LOGD=/workspace/cx/agy_exp/logs

rm -f ${LOGD}/WAVE3_XFIT_MAIN_DONE ${LOGD}/WAVE3_MAIN_DONE

echo "=== [0/4] WAITING FOR WAVE2_V2_MAIN_DONE & QBS_DONE ($(date -u +%H:%M:%SZ)) ==="
until [ -f ${LOGD}/WAVE2_V2_MAIN_DONE ] && grep -q "QBS_DONE" /workspace/cx/logs/night_main.status 2>/dev/null; do
  sleep 20
done
while pgrep -f "train_wlob3.py|train.py --name|cmp_q.py" >/dev/null; do
  sleep 15
done
sleep 5

for s in 96 197 300; do
  [ -s /workspace/cx/agy_exp/runs/WL3HZV1_s${s}.pt ] || { echo "Missing WL3HZV1_s${s}.pt"; exit 1; }
  [ -s /workspace/cx/agy_exp/runs/WL3HZV2_s${s}.pt ] || { echo "Missing WL3HZV2_s${s}.pt"; exit 1; }
done

echo "=== [1/4] SHIPPING WL3HZV2 TO S2 & BUILDING XFIT SUPER-TEACHERS SUPAF + SUPBF ($(date -u +%H:%M:%SZ)) ==="
for t in 1 2 3 4; do
  $SCP /workspace/cx/agy_exp/runs/WL3HZV2_s96.pt /workspace/cx/agy_exp/runs/WL3HZV2_s197.pt /workspace/cx/agy_exp/runs/WL3HZV2_s300.pt ${S2}:/dev/shm/agy_r2/ && break
  sleep 10
done

rm -rf /tmp/agy_tch /dev/shm/agy_xfit /dev/shm/agy_r2
mkdir -p /tmp/agy_tch /dev/shm/agy_xfit
ln -sfn /tmp/agy_tch /dev/shm/agy_r2

for t in 1 2 3 4; do
  $SCP \
    "${S2}:/dev/shm/agy_r2/WLOB2R_e9_s96.pt" \
    "${S2}:/dev/shm/agy_r2/WLOB2R_e9_s197.pt" \
    "${S2}:/dev/shm/agy_r2/WLOB2R_e9_s300.pt" \
    "${S2}:/dev/shm/agy_r2/WLOB2M_s96.pt" \
    "${S2}:/dev/shm/agy_r2/WLOB2M_s197.pt" \
    "${S2}:/dev/shm/agy_r2/WLOB2M_s300.pt" \
    "${S2}:/dev/shm/agy_r2/WLOB2RW_s96.pt" \
    "${S2}:/dev/shm/agy_r2/WLOB2RW_s197.pt" \
    "${S2}:/dev/shm/agy_r2/WLOB2MW_s96.pt" \
    "${S2}:/dev/shm/valid_tchMQVF.npy" \
    "${S2}:/dev/shm/valid_tchMQUBF.npy" \
    /tmp/agy_tch/ && break
  sleep 10
done

$PY - << 'PYEOF'
import numpy as np
D = "/workspace/cx/data/"
OUT = "/tmp/agy_tch/"
UN = np.array([0.125, 0.241, 0.469, 0.657], np.float32)
r = np.argmin(np.abs(np.load(D + "valid_unit.npy")[:, None] - UN[None]), 1)
va = np.load(OUT + "valid_tchMQVF.npy", mmap_mode="r")
vb = np.load(OUT + "valid_tchMQUBF.npy", mmap_mode="r")
o = np.lib.format.open_memmap(OUT + "valid_tchMQU0F.npy", mode="w+", dtype=np.float16, shape=va.shape)
for i in range(0, len(r), 256):
    j = slice(i, min(i + 256, len(r)))
    x = np.array(va[j])
    m3 = (r[j] == 3)
    x[m3] = np.asarray(vb[j])[m3]
    o[j] = x
o.flush()
print("valid_tchMQU0F ready on main", flush=True)
PYEOF

$PY -u /workspace/cx/agy_exp/mix_super_v3.py \
  --mode xfit --outs SUPAF,SUPBF --fars MQU0F,MQUBF --outdir /tmp/agy_tch --bs 32 \
  --alphas "0.30,0.65,0.70,0.65;0.25,0.60,0.65,0.60" \
  --members WL3HZV1_s96,WL3HZV1_s197,WL3HZV1_s300,WLOB2R_e9_s96,WLOB2R_e9_s197,WLOB2R_e9_s300,WLOB2M_s96,WLOB2M_s197,WLOB2M_s300:WL3HZV2_s96,WL3HZV2_s197,WL3HZV2_s300,WLOB2RW_s96,WLOB2RW_s197,WLOB2MW_s96 \
  --weights 3,3,3,1.5,1.5,1.5,0.5,0.5,0.5:3,3,3,2.25,2.25,1.5 \
  --mirtch 1 --mirreg 1,2,3 \
  > ${LOGD}/mix_SUPABF_xfit.log 2>&1

grep -q "MIX_SUPER_V3_DONE" ${LOGD}/mix_SUPABF_xfit.log
cat ${LOGD}/mix_SUPABF_xfit.log

for t in 1 2 3 4; do
  $SCP /tmp/agy_tch/valid_tchSUPAF.npy /tmp/agy_tch/valid_tchSUPBF.npy ${S2}:/dev/shm/agy_r2/ && break
  sleep 10
done

mv /tmp/agy_tch/valid_tchSUPAF.npy /dev/shm/agy_xfit/valid_tchSUPAF.npy
mv /tmp/agy_tch/valid_tchSUPBF.npy /dev/shm/agy_xfit/valid_tchSUPBF.npy
rm -f /tmp/agy_tch/*.pt /tmp/agy_tch/valid_tchMQ*.npy /dev/shm/agy_r2
df -h / /dev/shm
touch ${LOGD}/WAVE3_XFIT_MAIN_DONE
echo "=== XFIT SUPAF + SUPBF READY & SHIPPED TO S2 ($(date -u +%H:%M:%SZ)) ==="

C="--cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --maskfloor 0.1 --kd 30 --dist 1.0 --unmix 1 --sside 48 --hier 128 --kdreg 0.5,0.5,0.5,2 --compile 1 --fast 1 --graph 1"
M="$C --epochs 14 --lr 0.001 --addvalid all --vrep 3 --subset data/subset_all.npy --evals 2"
F="$C --epochs 3 --lr 0.0002 --validonly all --vrep 1 --evals 1 --seed 7"

stu() {
  local nm=$1; local qtd=$2; local tch=$3; local sd=$4; local ex=$5
  CX_QTD=${qtd} $PY train.py --name ${nm} $M --teacher /tmp/agy_tch/train_tch${tch}.npy ${ex} --seed ${sd} > ${LOGD}/${nm}.log 2>&1 || \
  CX_QTD=${qtd} $PY train.py --name ${nm} $M --teacher /tmp/agy_tch/train_tch${tch}.npy ${ex} --seed ${sd} > ${LOGD}/${nm}.log 2>&1
}

fstep() {
  local outn=$1; local qtd=$2; local tch=$3; local ex=$4; local initn=$5
  CX_QTD=${qtd} $PY train.py --name ${outn} $F --teacher /tmp/agy_tch/train_tch${tch}.npy ${ex} --init runs/${initn}_last.pt > ${LOGD}/${outn}.log 2>&1 || \
  CX_QTD=${qtd} $PY train.py --name ${outn} $F --teacher /tmp/agy_tch/train_tch${tch}.npy ${ex} --init runs/${initn}_last.pt > ${LOGD}/${outn}.log 2>&1
}

echo "=== [2/4] SIDE-B SUPER-MINGRU STUDENTS MB15W_s96 + MB25W_s197 + F-STEPS ($(date -u +%H:%M:%SZ)) ==="
for t in 1 2 3 4; do
  $SCP "${S2}:/dev/shm/agy_r2/train_tchSUPB.npy" "${S2}:/dev/shm/agy_r2/valid_tchSUPB.npy" /tmp/agy_tch/ && break
  sleep 15
done
df -h / /dev/shm

stu MB15W_s96 0 SUPB 96 "--sx 256,2048 --tick 3 --nb 15" &
P1=$!
sleep 45
stu MB25W_s197 0 SUPB 197 "--sx 256,2048 --tick 1 --nb 25" &
P2=$!
wait $P1
wait $P2

[ -s runs/MB15W_s96_last.pt ] && [ -s runs/MB25W_s197_last.pt ] || { echo "MBW failed"; exit 1; }
ln -sfn /tmp/agy_tch/train_tchSUPB.npy /tmp/agy_tch/train_tchSUPBF.npy
ln -sfn /dev/shm/agy_xfit/valid_tchSUPBF.npy /tmp/agy_tch/valid_tchSUPBF.npy

fstep MB15WF_s96 0 SUPBF "--sx 256,2048 --tick 3 --nb 15" MB15W_s96 &
P1=$!
sleep 25
fstep MB25WF_s197 0 SUPBF "--sx 256,2048 --tick 1 --nb 25" MB25W_s197 &
P2=$!
wait $P1
wait $P2

[ -s runs/MB15WF_s96.pt ] && [ -s runs/MB25WF_s197.pt ] || { echo "MBWF failed"; exit 1; }
rm -f /tmp/agy_tch/*SUPB* /dev/shm/agy_xfit/valid_tchSUPBF.npy runs/MB15W_s96_last.pt runs/MB25W_s197_last.pt runs/MB15WF_s96_last.pt runs/MB25WF_s197_last.pt
df -h / /dev/shm

echo "=== [3/4] SIDE-A SUPER-MINGRU STUDENTS MA15W_s96 + MA25W_s197 + F-STEPS ($(date -u +%H:%M:%SZ)) ==="
for t in 1 2 3 4; do
  $SCP "${S2}:/dev/shm/agy_r2/train_tchSUPA.npy" "${S2}:/dev/shm/agy_r2/valid_tchSUPA.npy" /tmp/agy_tch/ && break
  sleep 15
done
df -h / /dev/shm

stu MA15W_s96 1 SUPA 96 "--tick 3 --nb 15" &
P1=$!
sleep 45
stu MA25W_s197 1 SUPA 197 "--tick 1 --nb 25" &
P2=$!
wait $P1
wait $P2

[ -s runs/MA15W_s96_last.pt ] && [ -s runs/MA25W_s197_last.pt ] || { echo "MAW failed"; exit 1; }
ln -sfn /tmp/agy_tch/train_tchSUPA.npy /tmp/agy_tch/train_tchSUPAF.npy
ln -sfn /dev/shm/agy_xfit/valid_tchSUPAF.npy /tmp/agy_tch/valid_tchSUPAF.npy

fstep MA15WF_s96 1 SUPAF "--tick 3 --nb 15" MA15W_s96 &
P1=$!
sleep 25
fstep MA25WF_s197 1 SUPAF "--tick 1 --nb 25" MA25W_s197 &
P2=$!
wait $P1
wait $P2

[ -s runs/MA15WF_s96.pt ] && [ -s runs/MA25WF_s197.pt ] || { echo "MAWF failed"; exit 1; }
rm -rf /tmp/agy_tch /dev/shm/agy_xfit runs/MA15W_s96_last.pt runs/MA25W_s197_last.pt runs/MA15WF_s96_last.pt runs/MA25WF_s197_last.pt
df -h / /dev/shm

ls -lh runs/MA15WF_s96.pt runs/MA25WF_s197.pt runs/MB15WF_s96.pt runs/MB25WF_s197.pt
touch ${LOGD}/WAVE3_MAIN_DONE
echo "=== [4/4] ALL WAVE3 SUPER-MINGRU STUDENTS FINISHED ON MAIN ($(date -u +%H:%M:%SZ)) ==="
