#!/bin/bash
set -e
cd /workspace/cx
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1 TORCHINDUCTOR_COMPILE_THREADS=1

ln -sf /dev/shm/train_tchE8ATK.npy /dev/shm/train_tchG4A_oof.npy
ln -sf /dev/shm/train_tchLTA.npy /dev/shm/train_tchG4B_oof.npy

echo "=== STEP 1: 100% Blind V2 Verification (F-step on V1 with tchG3A_oof vs tchG4A_oof) ==="
/venv/main/bin/python -c "
import os, sys, subprocess, numpy as np, torch
os.environ['CX_FASTSCAN'] = '1'
sys.path.insert(0, '/workspace/cx')
import common
from common import load, splits, D, WARM, CLIP, Net, L, score
from make_csub6_tkspr import get_m1rs_15, get_m1rs_25_t5

sp = splits(); v1, v2 = sp['v1'], sp['v2']
VX, VY = load('valid')
VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:], np.float32)
UNITS = np.array([0.125, 0.241, 0.469, 0.657], np.float32)
VR = np.argmin(np.abs(np.load(D + 'valid_unit.npy')[:, None] - UNITS[None]), 1)
C_LT = np.load(D + 'lt_cluster_valid.npy')

VX_ram = np.asarray(VX)
SW = np.load('/workspace/cx/eda2/f4_prevedibilita/spread_w.npy').astype(np.float32)
VS = np.zeros((len(VX), L), np.int64)
for s in range(len(VX)):
    r = VR[s]; w = SW[r]
    VS[s] = np.clip(np.rint(VX_ram[s, :, :22].astype(np.float32) @ w[:22] + w[22]).astype(np.int64) - 1, 0, 3)

VS_gpu = torch.from_numpy(VS).cuda()
VR_gpu = torch.from_numpy(VR).cuda()
m1rs15, m0rs15 = get_m1rs_15()
m1rs25, m0rs25 = get_m1rs_25_t5()
m1rs15_g = torch.from_numpy(m1rs15).cuda()
m0rs15_g = torch.from_numpy(m0rs15).cuda()
m1rs25_g = torch.from_numpy(m1rs25).cuda()
m0rs25_g = torch.from_numpy(m0rs25).cuda()
w15_g = torch.tensor([0.65, 0.50, 0.40, 0.45], device='cuda', dtype=torch.float32)

def eval_v2(ck_path):
    ck = torch.load(ck_path, weights_only=False)
    cfg = dict(ck['cfg']); sd = ck['sd']
    nb = sd['m1'].shape[1]; common.NB = nb
    m = Net(ck['dscale'], **cfg).cuda().eval()
    m.load_state_dict(sd, strict=False)
    m1r = sd['m1r'].cuda().float(); m0r = sd['m0r'].cuda().float()
    out = np.zeros((len(v2), L, 2), dtype=np.float32)
    with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16):
        for i in range(0, len(v2), 64):
            sub = v2[i:i+64]
            x = torch.from_numpy(np.asarray(VX_ram[sub], np.float32)).cuda()
            r_sub = VR_gpu[sub]
            st = None; p_l = []
            for t in range(0, L, 2500):
                out_c, st = Net.forward(m, x[:, t:t+2500], st)
                lg = out_c[..., 2:].float().view(len(sub), -1, 2, nb)
                vs_c = VS_gpu[sub, t:t+2500]
                is_r02 = ((r_sub == 0) | (r_sub == 2))[:, None, None, None]
                pr1 = lg[..., :15].softmax(-1); pr2 = lg[..., 15:].softmax(-1)
                w1_15 = torch.where(is_r02, m1rs15_g[r_sub[:, None], vs_c] * w15_g[r_sub][:, None, None, None], m1r[r_sub, :, :15][:, None])
                w0_15 = torch.where(is_r02, m0rs15_g[r_sub[:, None], vs_c], m0r[r_sub, :, :15][:, None])
                w1_25 = torch.where(is_r02, m1rs25_g[r_sub[:, None], vs_c] * (1.0 - w15_g[r_sub])[:, None, None, None], m1r[r_sub, :, 15:][:, None])
                w0_25 = torch.where(is_r02, m0rs25_g[r_sub[:, None], vs_c], m0r[r_sub, :, 15:][:, None])
                p_c = (pr1 * w1_15).sum(-1) / ((pr1 * w0_15).sum(-1) + 1e-4) + (pr2 * w1_25).sum(-1) / ((pr2 * w0_25).sum(-1) + 1e-4)
                p_l.append(p_c)
            out[i:i+len(sub)] = torch.cat(p_l, 1).cpu().numpy()
    return out

y = np.asarray(VY[v2], np.float32); m = VM[v2]; r = VR[v2]; c_v2 = C_LT[v2]
def rep(p, name):
    s_all = score(y, p, m)[0]
    sa = score(y[r != 3], p[r != 3], m[r != 3])[0]
    sr3 = score(y[r == 3], p[r == 3], m[r == 3])[0]
    noc1 = (r == 3) & (c_v2 != 1)
    s_noc1 = score(y[noc1], p[noc1], m[noc1])[0]
    print(f'{name:36s} | ALL:{s_all:.5f} | SideA:{sa:.5f} | r3:{sr3:.5f} | r3-noc1:{s_noc1:.5f}', flush=True)

for t_tag, t_path in [('G3_OOF', '/dev/shm/train_tchG3A_oof.npy'), ('G4_OOF', '/dev/shm/train_tchG4A_oof.npy')]:
    ps = []
    for sd_, init_p in [(197, 'runs/LE8FTK40_s197_last.pt'), (300, 'runs/LE8FTK40_s300_last.pt')]:
        cname = f'TMP_{t_tag}_{sd_}'
        cmd = f'/venv/main/bin/python train.py --name {cname} --validonly v1 --epochs 3 --lr 0.0002 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --maskfloor 0.1 --teacher {t_path} --kd 30 --dist 1.0 --unmix 1 --sside 48 --hier 128 --kdreg 0.5,0.5,0.5,2 --evals 1 --compile 1 --graph 1 --fast 1 --tick 5 --nb 40 --init {init_p} --seed {sd_} > /dev/null 2>&1'
        subprocess.run(cmd, shell=True, check=True)
        p = eval_v2(f'runs/{cname}_last.pt')
        rep(p, f'{t_tag} single s{sd_} [V2 blind]')
        ps.append(p)
        os.system(f'rm -f runs/{cname}*.pt')
    rep(0.5*(ps[0]+ps[1]), f'{t_tag} 2-seed ensemble [V2 blind]')
"

COMMON="--validonly all --epochs 3 --lr 0.0002 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --maskfloor 0.1 --kd 30 --dist 1.0 --unmix 1 --sside 48 --hier 128 --kdreg 0.5,0.5,0.5,2 --evals 1 --compile 1 --graph 1 --fast 1"

echo "=== 1/9 PARF_G4_TK40_s96 ==="
/venv/main/bin/python train.py --name PARF_G4_TK40_s96 $COMMON --teacher /dev/shm/train_tchG4A_oof.npy --tick 5 --nb 40 --init runs/PATK40_c1000_s96_last.pt --seed 96 > logs/PARF_G4_TK40_s96.log 2>&1
grep EVAL logs/PARF_G4_TK40_s96.log

echo "=== 2/9 PARF_G4_TK40E_s197 ==="
/venv/main/bin/python train.py --name PARF_G4_TK40E_s197 $COMMON --teacher /dev/shm/train_tchG4A_oof.npy --tick 5 --nb 40 --init runs/PATK40E_s197_last.pt --seed 197 > logs/PARF_G4_TK40E_s197.log 2>&1
grep EVAL logs/PARF_G4_TK40E_s197.log

echo "=== 3/9 PARF_G4_TK40E_s300 ==="
/venv/main/bin/python train.py --name PARF_G4_TK40E_s300 $COMMON --teacher /dev/shm/train_tchG4A_oof.npy --tick 5 --nb 40 --init runs/PATK40E_s300_last.pt --seed 300 > logs/PARF_G4_TK40E_s300.log 2>&1
grep EVAL logs/PARF_G4_TK40E_s300.log

echo "=== 4/9 PARF_G4_TK15E_s96 ==="
/venv/main/bin/python train.py --name PARF_G4_TK15E_s96 $COMMON --teacher /dev/shm/train_tchG4A_oof.npy --tick 3 --nb 15 --init runs/PATK15E_s96_last.pt --seed 96 > logs/PARF_G4_TK15E_s96.log 2>&1
grep EVAL logs/PARF_G4_TK15E_s96.log

echo "=== 5/9 PARF_G4_TK25_s197 ==="
/venv/main/bin/python train.py --name PARF_G4_TK25_s197 $COMMON --teacher /dev/shm/train_tchG4A_oof.npy --tick 1 --nb 25 --init runs/PATK25_s197_last.pt --seed 197 > logs/PARF_G4_TK25_s197.log 2>&1
grep EVAL logs/PARF_G4_TK25_s197.log

echo "=== 6/9 QBRF_G4_TK40E_s96 ==="
/venv/main/bin/python train.py --name QBRF_G4_TK40E_s96 $COMMON --teacher /dev/shm/train_tchG4B_oof.npy --sx 256,2048 --tick 5 --nb 40 --init runs/QBTK40E_s96_last.pt --seed 96 > logs/QBRF_G4_TK40E_s96.log 2>&1
grep EVAL logs/QBRF_G4_TK40E_s96.log

echo "=== 7/9 QBRF_G4_TK40E_s197 ==="
/venv/main/bin/python train.py --name QBRF_G4_TK40E_s197 $COMMON --teacher /dev/shm/train_tchG4B_oof.npy --sx 256,2048 --tick 5 --nb 40 --init runs/QBTK40E_s197_last.pt --seed 197 > logs/QBRF_G4_TK40E_s197.log 2>&1
grep EVAL logs/QBRF_G4_TK40E_s197.log

echo "=== 8/9 QBRF_G4_TK25_s197 ==="
/venv/main/bin/python train.py --name QBRF_G4_TK25_s197 $COMMON --teacher /dev/shm/train_tchG4B_oof.npy --sx 256,2048 --tick 1 --nb 25 --init runs/QBTK25_s197_last.pt --seed 197 > logs/QBRF_G4_TK25_s197.log 2>&1
grep EVAL logs/QBRF_G4_TK25_s197.log

echo "=== 9/9 QBRF_G4_TK15E_s96 ==="
/venv/main/bin/python train.py --name QBRF_G4_TK15E_s96 $COMMON --teacher /dev/shm/train_tchG4B_oof.npy --sx 256,2048 --tick 3 --nb 15 --init runs/QBTK15E_s96_last.pt --seed 96 > logs/QBRF_G4_TK15E_s96.log 2>&1
grep EVAL logs/QBRF_G4_TK15E_s96.log

echo "ALL 9 G4 F-STEPS COMPLETE!"
