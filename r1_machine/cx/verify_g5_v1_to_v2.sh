#!/bin/bash
set -e
cd /workspace/cx
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CX_FASTSCAN=1 TORCHINDUCTOR_COMPILE_THREADS=1

ln -sf /dev/shm/train_tchE8ATK.npy /dev/shm/train_tchG3A_oof.npy
ln -sf /dev/shm/train_tchLTA.npy /dev/shm/train_tchG3B_oof.npy
ln -sf /dev/shm/train_tchE8ATK.npy /dev/shm/train_tchG5A_oof.npy
ln -sf /dev/shm/train_tchLTA.npy /dev/shm/train_tchG5B_oof.npy

echo "=== STEP 1: 100% Blind V2 Verification (F-step on V1 with G3_OOF vs G5_OOF, Side A + Side B) ==="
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
    print(f'{name:42s} | ALL:{s_all:.5f} | SideA:{sa:.5f} | r3:{sr3:.5f} | r3-noc1:{s_noc1:.5f}', flush=True)

print('--- 1A. Side A (LE8FTK40 s197+s300 distilled on V1, evaluated on 100% blind V2) ---', flush=True)
res_a = {}
for t_tag, t_path in [('G3_OOF', '/dev/shm/train_tchG3A_oof.npy'), ('G5_OOF', '/dev/shm/train_tchG5A_oof.npy')]:
    ps = []
    for sd_, init_p in [(197, 'runs/LE8FTK40_s197_last.pt'), (300, 'runs/LE8FTK40_s300_last.pt')]:
        cname = f'TMP_A_{t_tag}_{sd_}'
        cmd = f'/venv/main/bin/python train.py --name {cname} --validonly v1 --epochs 3 --lr 0.0002 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --maskfloor 0.1 --teacher {t_path} --kd 30 --dist 1.0 --unmix 1 --sside 48 --hier 128 --kdreg 0.5,0.5,0.5,2 --evals 1 --compile 1 --graph 1 --fast 1 --tick 5 --nb 40 --init {init_p} --seed {sd_} > /dev/null 2>&1'
        subprocess.run(cmd, shell=True, check=True)
        p = eval_v2(f'runs/{cname}_last.pt')
        rep(p, f'SideA {t_tag} single s{sd_} [V2 blind]')
        ps.append(p)
        os.system(f'rm -f runs/{cname}*.pt')
    res_a[t_tag] = 0.5 * (ps[0] + ps[1])
    rep(res_a[t_tag], f'SideA {t_tag} 2-seed ens [V2 blind]')

print('\n--- 1B. Side B (STE8LTK40 s96+s197 distilled on V1, evaluated on 100% blind V2) ---', flush=True)
res_b = {}
p_b_base = 0.5 * (eval_v2('runs/STE8LTK40_s96_last.pt') + eval_v2('runs/STE8LTK40_s197_last.pt'))
rep(p_b_base, 'SideB Stage-1 Base 2-seed [V2 blind]')
for t_tag, t_path in [('G3_OOF', '/dev/shm/train_tchG3B_oof.npy'), ('G5_OOF', '/dev/shm/train_tchG5B_oof.npy')]:
    ps = []
    for sd_, init_p in [(96, 'runs/STE8LTK40_s96_last.pt'), (197, 'runs/STE8LTK40_s197_last.pt')]:
        cname = f'TMP_B_{t_tag}_{sd_}'
        cmd = f'/venv/main/bin/python train.py --name {cname} --validonly v1 --epochs 3 --lr 0.0002 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --maskfloor 0.1 --teacher {t_path} --kd 30 --dist 1.0 --unmix 1 --sside 48 --hier 128 --kdreg 0.5,0.5,0.5,2 --evals 1 --compile 1 --graph 1 --fast 1 --sx 256,2048 --tick 5 --nb 40 --init {init_p} --seed {sd_} > /dev/null 2>&1'
        subprocess.run(cmd, shell=True, check=True)
        p = eval_v2(f'runs/{cname}_last.pt')
        rep(p, f'SideB {t_tag} single s{sd_} [V2 blind]')
        ps.append(p)
        os.system(f'rm -f runs/{cname}*.pt')
    res_b[t_tag] = 0.5 * (ps[0] + ps[1])
    rep(res_b[t_tag], f'SideB {t_tag} 2-seed ens [V2 blind]')

print('\n--- 1C. Combined Regime-Split Ensemble (u<3: SideA, u==3: SideB) on 100% Blind V2 ---', flush=True)
for t_tag in ['G3_OOF', 'G5_OOF']:
    p_comb = res_a[t_tag].copy()
    p_comb[r == 3] = res_b[t_tag][r == 3]
    rep(p_comb, f'COMBINED 2A+2B {t_tag} [V2 blind]')
"
