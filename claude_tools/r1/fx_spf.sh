#!/bin/bash
# "F last" order check on hold: specialist twin -> short valid-only fine-tune restricted to the regime (production F teacher CT3F, all valid sequences of the regime, 3 epochs, lr 2e-4).
# All valid sequences are used, so V2 is in sample for these nets: judge on HOLD only (does F after the specialisation keep the train-period gain?).
cd /workspace/cx; PY=/venv/main/bin/python
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NT=4 CX_EVAL_BS=12 CX_NOPIN=1 CX_FASTSCAN=1
LOG=logs/fx_spec.log; st() { echo "$1 $(date -u +%FT%TZ)" >> $LOG; }
$PY - <<'PY'
s = open('/workspace/cx/agy_exp/train_wlob5_vr.py').read()
a = "    nb_steps = int((len(fit) + len(_va)) / a.bs * a.epochs) if not a.validonly else int((1873 if a.validonly == 'all' else 936) / a.bs * a.epochs)\n"
b = ("    _vo = None\n    if a.validonly:\n        _vo = np.arange(1873) if a.validonly == 'all' else sp['v1']\n        if os.environ.get('CX_VREG', '') != '':\n"
     "            _vo = _vo[np.argmin(np.abs(VUNIT[_vo][:, None] - np.array([.125, .241, .469, .657])[None]), 1) == int(os.environ['CX_VREG'])]; print('valid-only pool restricted to regime', os.environ['CX_VREG'], len(_vo), flush=True)\n"
     "    nb_steps = int((len(fit) + len(_va)) / a.bs * a.epochs) if not a.validonly else int(len(_vo) / a.bs * a.epochs)\n")
c = "        pool = -1 - (np.arange(1873) if a.validonly == 'all' else sp['v1'])\n"; d = "        pool = -1 - _vo\n"
assert s.count(a) == 1 and s.count(c) == 1
open('/workspace/cx/agy_exp/train_wlob5_vr2.py', 'w').write(s.replace(a, b).replace(c, d)); import ast; ast.parse(open('/workspace/cx/agy_exp/train_wlob5_vr2.py').read()); print('trainer vr2 written')
PY
W5="--layers 3 --hid 192 --s_hid 48 --rk_hid 8 --inst_hid 128 --um_var 3 --hzt 4,16,64,256 --hzg 1.0 --hzm 0.5 --tdb 1.0 --kd 30 --kdreg 1.0,0.75,0.75,2.0 --save_all_evals 0"
RG80=rglru-H192-k4-c1536-g80; GLA=gla-H6-k8-d32-c1536-g60; MIR="--mirror exact --pmirror 0.5 --mirreg 1,2,3"
fr() { n=$1; init=$2; r=$3; cell=$4; seed=$5; shift 5
  CX_VREG=$r $PY -u agy_exp/train_wlob5_vr2.py --name $n --outdir /workspace/cx/runs_x --cell $cell $W5 "$@" --odrop 0.03 --ema 0.98 --epochs 3.0 --lr 0.0002 --wd 0.01 --addvalid v1 --vrep 1 --validonly all --teacher /dev/shm/tch/train_tchCT3F.npy --init $init --seed $seed --evals 1 > logs/$n.log 2>&1
  if grep -q "^DONE" logs/$n.log && [ -s runs_x/$n.pt ]; then $PY fx_infer_hold.py $n=runs_x/$n.pt >> $LOG 2>&1; st "SPEC_OK $n"; else st "SPEC_FAIL $n"; fi; }
st SPF_START
( fr SPF_C6_r3b runs_x/SPC6_r3b.pt 3 $RG80 96 --mirror "" ) &
sleep 30
( fr SPF_G4_r3b runs_x/SPG4_r3b.pt 3 $GLA 197 --mirror "" ) &
sleep 30
( fr SPF_C4M_r2 runs_x/SPC4M_r2.pt 2 $RG80 96 $MIR ) &
wait
st SPF_DONE
A="S=T_SPC6_r3b SF=T_SPF_C6_r3b GS=T_SPG4_r3b GF=T_SPF_G4_r3b B=T_STW5C6N_s96 G=T_STW5GCT4N_s197"
$PY fx_lay.py hold 3 $A -- PAIR_BASE=B:.55+G:.45 PAIR_SPEC=S:.55+GS:.45 PAIR_SPEC_F=SF:.55+GF:.45 RG_SPEC=S:1 RG_SPEC_F=SF:1 GLA_SPEC=GS:1 GLA_SPEC_F=GF:1
$PY fx_lay.py hold 2 B=T_STW5CT4MN_s96 S=T_SPC4M_r2 SF=T_SPF_C4M_r2 -- BASE=B:1 SPEC=S:1 SPEC_F=SF:1
for n in SPF_C6_r3b SPF_G4_r3b SPF_C4M_r2; do grep -h "valid-only pool\|nb_steps" logs/$n.log | grep -o "valid-only pool.*\|nb_steps: [0-9]*" | tr "\n" " "; echo; done
