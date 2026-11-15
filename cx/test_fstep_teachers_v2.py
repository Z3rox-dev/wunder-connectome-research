"""Strict Out-Of-Sample (Train + V1 -> V2) test of the 3-epoch F-step across teachers
on the exact Train+V1 twin of RT70a (STE8TK15E_s96 + STE8TK25_s197, 100% blind to V2)."""
import os, sys, subprocess, numpy as np, torch
os.environ['CX_FASTSCAN'] = '1'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
sys.path.insert(0, '/workspace/cx')
from common import *
from make_csub6_tkspr import get_m1rs_15

sp = splits()
v1, v2 = sp['v1'], sp['v2']
VX, VY = load('valid')
VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:], np.float32)
UNITS = np.array([0.125, 0.241, 0.469, 0.657], np.float32)
VR = np.argmin(np.abs(np.load(D + 'valid_unit.npy')[:, None] - UNITS[None]), 1)

VX_ram = np.asarray(VX)
SW = np.load('/workspace/cx/eda2/f4_prevedibilita/spread_w.npy')
VS = np.zeros((len(VX), L), np.int64)
for s in range(len(VX)):
    r = VR[s]; w = SW[r]
    VS[s] = np.clip(np.rint(VX_ram[s, :, :22].astype(np.float32) @ w[:22] + w[22]).astype(np.int64) - 1, 0, 3)

VS_gpu = torch.from_numpy(VS).cuda()
VR_gpu = torch.from_numpy(VR).cuda()
m1rs_np, m0rs_np = get_m1rs_15()
m1rs_gpu = torch.from_numpy(m1rs_np).cuda()
m0rs_gpu = torch.from_numpy(m0rs_np).cuda()

import common
def eval_ckpt_v2(ck_path, use_spr=False):
    ck = torch.load(ck_path, weights_only=False)
    cfg = dict(ck['cfg'])
    sd = ck['sd']
    nb = sd['m1'].shape[1]
    common.NB = nb
    m = Net(ck['dscale'], **cfg).cuda().eval()
    m.load_state_dict(sd, strict=False)
    m1r = sd['m1r'].cuda().float()
    m0r = sd['m0r'].cuda().float()
    out = np.zeros((len(v2), L, 2), dtype=np.float32)
    with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16):
        for i in range(0, len(v2), 64):
            sub = v2[i:i+64]
            x = torch.from_numpy(np.asarray(VX_ram[sub], np.float32)).cuda()
            r_sub = VR_gpu[sub]
            st = None; p_l = []
            for t in range(0, L, 2500):
                out_c, st = m(x[:, t:t+2500], st)
                lg = out_c[..., 2:].float().view(len(sub), -1, 2, nb)
                pr = lg.softmax(-1)
                if use_spr and nb == 15:
                    vs_c = VS_gpu[sub, t:t+2500]
                    is_r02 = ((r_sub == 0) | (r_sub == 2))[:, None, None, None]
                    w1 = torch.where(is_r02, m1rs_gpu[r_sub[:, None], vs_c], m1r[r_sub][:, None])
                    w0 = torch.where(is_r02, m0rs_gpu[r_sub[:, None], vs_c], m0r[r_sub][:, None])
                else:
                    w1 = m1r[r_sub][:, None]
                    w0 = m0r[r_sub][:, None]
                p_c = (pr * w1).sum(-1) / ((pr * w0).sum(-1) + 1e-4)
                p_l.append(p_c)
            out[i:i+len(sub)] = torch.cat(p_l, 1).cpu().numpy()
    return out

def report_v2(pred, label):
    y = np.asarray(VY[v2], np.float32)
    m = VM[v2]
    r = VR[v2]
    s_all = score(y, pred, m)[0]
    sa = score(y[r != 3], pred[r != 3], m[r != 3])[0]
    sr = [score(y[r == k], pred[r == k], m[r == k])[0] for k in range(4)]
    print(f'{label:42s} | V2 ALL: {s_all:.5f} | SideA: {sa:.5f} | r0:{sr[0]:.5f} r1:{sr[1]:.5f} r2:{sr[2]:.5f} r3:{sr[3]:.5f}', flush=True)

os.system('ln -sf /dev/shm/train_tchE8.npy /dev/shm/train_tchTEST_ORIG.npy && ln -sf /dev/shm/valid_tchE8ARTK.orig.npy /dev/shm/valid_tchTEST_ORIG.npy')
os.system('ln -sf /dev/shm/train_tchE8.npy /dev/shm/train_tchTEST_PROD.npy && ln -sf /dev/shm/valid_tchE8ARTK.npy /dev/shm/valid_tchTEST_PROD.npy')
os.system('ln -sf /dev/shm/train_tchE8.npy /dev/shm/train_tchTEST_G2OOF.npy && ln -sf /dev/shm/valid_tchG2A_oof.npy /dev/shm/valid_tchTEST_G2OOF.npy')

p15_base = eval_ckpt_v2('runs/STE8TK15E_s96_last.pt', False)
p15_base_spr = eval_ckpt_v2('runs/STE8TK15E_s96_last.pt', True)
p25_base = eval_ckpt_v2('runs/STE8TK25_s197_last.pt', False)
report_v2(0.5 * (p15_base + p25_base), '0a. No F-Step (Base 15+25)')
report_v2(0.5 * (p15_base_spr + p25_base), '0b. No F-Step (Base 15_SPR+25)')

teachers = [
    ('INS (RT69 in-sample V1)', '/dev/shm/train_tchE8.npy'),
    ('ORIG_OOF (RT70a OOF)', '/dev/shm/train_tchTEST_ORIG.npy'),
    ('G2_PROD (RT73 35% in-sample)', '/dev/shm/train_tchTEST_PROD.npy'),
    ('G2_OOF (100% Pure G2 OOF)', '/dev/shm/train_tchTEST_G2OOF.npy'),
]

for t_label, t_path in teachers:
    tag = t_label.split()[0]
    c15_name = f'TMP_F15_{tag}'
    c25_name = f'TMP_F25_{tag}'
    cmd15 = f'/venv/main/bin/python train.py --name {c15_name} --validonly v1 --epochs 3 --lr 0.0002 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --maskfloor 0.1 --teacher {t_path} --kd 30 --dist 1.0 --unmix 1 --sside 48 --hier 128 --kdreg 0.5,0.5,0.5,2 --evals 1 --compile 1 --graph 1 --fast 1 --tick 3 --nb 15 --init runs/STE8TK15E_s96_last.pt --seed 7 > /dev/null 2>&1'
    cmd25 = f'/venv/main/bin/python train.py --name {c25_name} --validonly v1 --epochs 3 --lr 0.0002 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --maskfloor 0.1 --teacher {t_path} --kd 30 --dist 1.0 --unmix 1 --sside 48 --hier 128 --kdreg 0.5,0.5,0.5,2 --evals 1 --compile 1 --graph 1 --fast 1 --tick 1 --nb 25 --init runs/STE8TK25_s197_last.pt --seed 7 > /dev/null 2>&1'
    subprocess.run(cmd15, shell=True, check=True)
    subprocess.run(cmd25, shell=True, check=True)
    p15 = eval_ckpt_v2(f'runs/{c15_name}_last.pt', False)
    p15_spr = eval_ckpt_v2(f'runs/{c15_name}_last.pt', True)
    p25 = eval_ckpt_v2(f'runs/{c25_name}_last.pt', False)
    report_v2(0.5 * (p15 + p25), f'{tag} (no SPR)')
    report_v2(0.5 * (p15_spr + p25), f'{tag} (+ SPR)')
    os.system(f'rm -f runs/{c15_name}*.pt runs/{c25_name}*.pt')
