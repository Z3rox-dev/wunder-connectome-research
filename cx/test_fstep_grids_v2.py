"""Strict Out-Of-Sample (Train + V1 -> V2) evaluation of 15-bin, 25-bin, and Dual-Grid 40-bin
models AFTER the 3-epoch F-step on V1 with the 100% pure OOF teacher (valid_tchG2A_oof.npy)."""
import os, sys, subprocess, numpy as np, torch
os.environ['CX_FASTSCAN'] = '1'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
sys.path.insert(0, '/workspace/cx')
import common
from common import *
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

def eval_v2(ck_path, use_spr=True):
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
                if nb == 15:
                    pr = lg.softmax(-1)
                    if use_spr:
                        w1 = torch.where(is_r02, m1rs15_g[r_sub[:, None], vs_c], m1r[r_sub][:, None])
                        w0 = torch.where(is_r02, m0rs15_g[r_sub[:, None], vs_c], m0r[r_sub][:, None])
                    else:
                        w1 = m1r[r_sub][:, None]; w0 = m0r[r_sub][:, None]
                    p_c = (pr * w1).sum(-1) / ((pr * w0).sum(-1) + 1e-4)
                elif nb == 40:
                    pr1 = lg[..., :15].softmax(-1); pr2 = lg[..., 15:].softmax(-1)
                    if use_spr:
                        w1_15 = torch.where(is_r02, m1rs15_g[r_sub[:, None], vs_c] * w15_g[r_sub][:, None, None, None], m1r[r_sub, :, :15][:, None])
                        w0_15 = torch.where(is_r02, m0rs15_g[r_sub[:, None], vs_c], m0r[r_sub, :, :15][:, None])
                        w1_25 = torch.where(is_r02, m1rs25_g[r_sub[:, None], vs_c] * (1.0 - w15_g[r_sub])[:, None, None, None], m1r[r_sub, :, 15:][:, None])
                        w0_25 = torch.where(is_r02, m0rs25_g[r_sub[:, None], vs_c], m0r[r_sub, :, 15:][:, None])
                    else:
                        w1_15 = m1r[r_sub, :, :15][:, None]; w0_15 = m0r[r_sub, :, :15][:, None]
                        w1_25 = m1r[r_sub, :, 15:][:, None]; w0_25 = m0r[r_sub, :, 15:][:, None]
                    p_c = (pr1 * w1_15).sum(-1) / ((pr1 * w0_15).sum(-1) + 1e-4) + (pr2 * w1_25).sum(-1) / ((pr2 * w0_25).sum(-1) + 1e-4)
                else:
                    pr = lg.softmax(-1)
                    w1 = m1r[r_sub][:, None]; w0 = m0r[r_sub][:, None]
                    p_c = (pr * w1).sum(-1) / ((pr * w0).sum(-1) + 1e-4)
                p_l.append(p_c)
            out[i:i+len(sub)] = torch.cat(p_l, 1).cpu().numpy()
    return out

os.system('ln -sf /dev/shm/train_tchE8.npy /dev/shm/train_tchTEST_G2OOF.npy && ln -sf /dev/shm/valid_tchG2A_oof.npy /dev/shm/valid_tchTEST_G2OOF.npy')
t_path = '/dev/shm/train_tchTEST_G2OOF.npy'

specs = [
    ('15_s197', 'runs/LE8FTK15E_s197_last.pt', 3, 15, 197),
    ('15_s300', 'runs/LE8FTK15E_s300_last.pt', 3, 15, 300),
    ('25_s197', 'runs/LE8FTK25_s197_last.pt', 1, 25, 197),
    ('25_s300', 'runs/LE8FTK25F_s300_last.pt', 1, 25, 300),
    ('40_s197', 'runs/LE8FTK40_s197_last.pt', 5, 40, 197),
    ('40_s300', 'runs/LE8FTK40_s300_last.pt', 5, 40, 300),
]

preds = {}
for tag, init_p, tk, nb, sd_ in specs:
    cname = f'TMP_FG_{tag}'
    cmd = f'/venv/main/bin/python train.py --name {cname} --validonly v1 --epochs 3 --lr 0.0002 --cell mingru-H192 --layers 2 --hid 192 --bs 16 --chunk 1000 --maskw data/train_pm.npy --maskfloor 0.1 --teacher {t_path} --kd 30 --dist 1.0 --unmix 1 --sside 48 --hier 128 --kdreg 0.5,0.5,0.5,2 --evals 1 --compile 1 --graph 1 --fast 1 --tick {tk} --nb {nb} --init {init_p} --seed {sd_} > /dev/null 2>&1'
    subprocess.run(cmd, shell=True, check=True)
    preds[tag] = eval_v2(f'runs/{cname}_last.pt', True)
    os.system(f'rm -f runs/{cname}*.pt')
    print(f'Finished F-step on V1 for {tag}', flush=True)

os.system('rm -f /dev/shm/train_tchTEST_G2OOF.npy /dev/shm/valid_tchTEST_G2OOF.npy')

y = np.asarray(VY[v2], np.float32); m = VM[v2]; r = VR[v2]; c_v2 = C_LT[v2]
def rep(p, name):
    s_all = score(y, p, m)[0]
    sa = score(y[r != 3], p[r != 3], m[r != 3])[0]
    sr = [score(y[r == k], p[r == k], m[r == k])[0] for k in range(4)]
    noc1 = (r == 3) & (c_v2 != 1)
    s_noc1 = score(y[noc1], p[noc1], m[noc1])[0]
    print(f'{name:38s} | ALL:{s_all:.5f} | SideA:{sa:.5f} | r0:{sr[0]:.5f} r1:{sr[1]:.5f} r2:{sr[2]:.5f} | r3:{sr[3]:.5f} r3-noc1:{s_noc1:.5f}', flush=True)

print('\n--- POST-FSTEP SINGLE MODELS ON V2 ---')
for k in ['15_s197', '15_s300', '25_s197', '25_s300', '40_s197', '40_s300']:
    rep(preds[k], k)

print('\n--- POST-FSTEP 2-MODEL ENSEMBLES ON V2 (matched seeds 197+300) ---')
rep(0.5*(preds['15_s197'] + preds['15_s300']), '2x 15-bin (s197+s300)')
rep(0.5*(preds['25_s197'] + preds['25_s300']), '2x 25-bin (s197+s300)')
rep(0.5*(preds['15_s197'] + preds['25_s300']), '15 + 25 (s197+s300) [RT70a style]')
rep(0.5*(preds['15_s300'] + preds['25_s197']), '15 + 25 (s300+s197) [RT70a style]')
rep(0.5*(preds['40_s197'] + preds['40_s300']), '2x 40-bin (s197+s300)')
rep(0.5*(preds['40_s197'] + preds['15_s300']), '40 + 15 (s197+s300)')
rep(0.5*(preds['15_s197'] + preds['40_s300']), '15 + 40 (s197+s300)')
rep(0.5*(preds['40_s197'] + preds['25_s300']), '40 + 25 (s197+s300)')
rep(0.5*(preds['25_s197'] + preds['40_s300']), '25 + 40 (s197+s300)')

print('\n--- POST-FSTEP 3 & 4 MODEL ENSEMBLES ON V2 ---')
rep((preds['40_s197'] + preds['40_s300'] + preds['25_s197'])/3, '40 + 40 + 25')
rep((preds['40_s197'] + preds['40_s300'] + preds['15_s197'])/3, '40 + 40 + 15')
rep((preds['40_s197'] + preds['25_s300'] + preds['15_s197'])/3, '40 + 25 + 15')
rep((preds['40_s197'] + preds['40_s300'] + preds['25_s197'] + preds['15_s300'])/4, '40 + 40 + 25 + 15 (4-model)')

