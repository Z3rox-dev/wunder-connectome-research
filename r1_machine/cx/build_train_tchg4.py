"""Build the Generation-4 Stage-1 Train Teacher (train_tchG4A_oof.npy, train_tchG4B_oof.npy) across all 5,321 Train sequences:
- Evaluates 40-bin Dual-Grid minGRU, TCN-40, and LRU-40 teachers with full SPR40 (m1rs_15 + m1rs_25_t5) on all 5,321 Train sequences.
- Blends with train_tchE8ATK.npy (Side A) and train_tchLTA.npy (Side B) using regime-aware weights."""
import os, sys, time
os.environ['CX_FASTSCAN'] = '1'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
import numpy as np, torch
sys.path.insert(0, '/workspace/cx')
import common
from common import load, D, WARM, CLIP, Net, L, EDGES

t0 = time.time()
X, Y = load('train')
WM = np.load(D + 'train_pm.npy', mmap_mode='r')
UNITS = np.array([0.125, 0.241, 0.469, 0.657], np.float32)
TR = np.argmin(np.abs(np.load(D + 'train_unit.npy')[:, None] - UNITS[None]), 1)

SW = np.load('/workspace/cx/eda2/f4_prevedibilita/spread_w.npy').astype(np.float32)

def get_m1rs_15():
    edges = torch.tensor(EDGES, device='cuda', dtype=torch.float32)
    m1rs = np.zeros((4, 4, 2, 15), np.float32)
    m0rs = np.full((4, 4, 2, 15), 1e-3, np.float32)
    for r in range(4):
        sel = np.where(TR == r)[0][:800]
        x = np.asarray(X[sel, WARM:, :22], dtype=np.float32)
        spr = np.clip(np.rint(x @ SW[r, :22] + SW[r, 22]).astype(np.int64) - 1, 0, 3).reshape(-1)
        st = torch.from_numpy(spr).cuda()
        yr = torch.from_numpy(np.asarray(Y[sel, WARM:])).cuda().float().reshape(-1, 2)
        ys = yr.clamp(-CLIP, CLIP)
        for s_ in range(4):
            ms = (st == s_)
            if ms.sum() < 100: continue
            for k in range(2):
                b = torch.bucketize(ys[ms, k].contiguous(), edges)
                cnt = torch.bincount(b, minlength=15).float().clamp_min(1)
                m1_ = (torch.bincount(b, weights=(ys[ms, k].abs() * ys[ms, k]).double(), minlength=15).float() / cnt).cpu().numpy()
                mz_ = (torch.bincount(b, weights=ys[ms, k].abs().double(), minlength=15).float() / cnt).cpu().numpy()
                m1rs[r, s_, k] = m1_; m0rs[r, s_, k] = np.where(mz_ > 0, mz_, 1e-3)
    return m1rs, m0rs

def get_m1rs_25_t5():
    edges25 = torch.tensor([-14.5, -12.5, -10.5] + [k + 0.5 for k in range(-9, 9)] + [10.5, 12.5, 14.5], device='cuda', dtype=torch.float32)
    m1rs = np.zeros((4, 4, 2, 25), np.float32)
    m0rs = np.full((4, 4, 2, 25), 1e-3, np.float32)
    for r in range(4):
        sel = np.where(TR == r)[0][:800]
        x = np.asarray(X[sel, WARM:, :22], dtype=np.float32)
        spr = np.clip(np.rint(x @ SW[r, :22] + SW[r, 22]).astype(np.int64) - 1, 0, 3).reshape(-1)
        st = torch.from_numpy(spr).cuda()
        yr = torch.from_numpy(np.asarray(Y[sel, WARM:])).cuda().float().reshape(-1, 2)
        ys = yr.clamp(-CLIP, CLIP)
        yt25 = ys / float(UNITS[r])
        for s_ in range(4):
            ms = (st == s_)
            if ms.sum() < 100: continue
            for k in range(2):
                b = torch.bucketize(yt25[ms, k].contiguous(), edges25)
                cnt = torch.bincount(b, minlength=25).float().clamp_min(1)
                m1_ = (torch.bincount(b, weights=(ys[ms, k].abs() * ys[ms, k]).double(), minlength=25).float() / cnt).cpu().numpy()
                mz_ = (torch.bincount(b, weights=ys[ms, k].abs().double(), minlength=25).float() / cnt).cpu().numpy()
                m1rs[r, s_, k] = m1_; m0rs[r, s_, k] = np.where(mz_ > 0, mz_, 1e-3)
    return m1rs, m0rs

m1rs15, m0rs15 = get_m1rs_15()
m1rs25, m0rs25 = get_m1rs_25_t5()
m1rs15_gpu = torch.from_numpy(m1rs15).cuda()
m0rs15_gpu = torch.from_numpy(m0rs15).cuda()
m1rs25_gpu = torch.from_numpy(m1rs25).cuda()
m0rs25_gpu = torch.from_numpy(m0rs25).cuda()
w15_gpu = torch.tensor([0.65, 0.50, 0.40, 0.45], device='cuda', dtype=torch.float32)
SW_gpu = torch.from_numpy(SW).cuda()

def predict_train(path):
    ck = torch.load(path, map_location='cuda', weights_only=False)
    c = dict(ck['cfg'])
    sd = dict(ck['sd'])
    nb = sd['m1'].shape[1] if 'm1' in sd else c.get('dist', 15)
    common.NB = nb
    tick = c.get('tick', 0)
    has_m1r = 'm1r' in sd
    m1r = sd['m1r'].float().cuda() if has_m1r else None
    m0r = sd['m0r'].float().cuda() if has_m1r else None

    m = Net(ck['dscale'], **c).cuda(); m.load_state_dict(sd, strict=False); m.eval()
    N = len(X)
    out = np.zeros((N, L, 2), np.float32)
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        for i in range(0, N, 64):
            sub = np.arange(i, min(N, i + 64))
            r_sub = torch.from_numpy(TR[sub]).cuda()
            if has_m1r:
                m.tick_r = r_sub
            x = torch.from_numpy(np.asarray(X[sub])).cuda().float()
            w_sub = SW_gpu[r_sub]
            ts_sub = torch.clamp(torch.round(torch.einsum('blf,bf->bl', x[:, :, :22], w_sub[:, :22]) + w_sub[:, 22:23]).long() - 1, 0, 3)
            st = None; p_l = []
            for t in range(0, L, 2500):
                out_c, st = Net.forward(m, x[:, t:t+2500], st)
                lg = out_c[..., 2:].float().view(len(sub), -1, 2, nb)
                vs_c = ts_sub[:, t:t+2500]
                is_r02 = ((r_sub == 0) | (r_sub == 2))[:, None, None, None]
                pr1 = lg[..., :15].softmax(-1); pr2 = lg[..., 15:].softmax(-1)
                w1_15 = torch.where(is_r02, m1rs15_gpu[r_sub[:, None], vs_c] * w15_gpu[r_sub][:, None, None, None], m1r[r_sub, :, :15][:, None])
                w0_15 = torch.where(is_r02, m0rs15_gpu[r_sub[:, None], vs_c], m0r[r_sub, :, :15][:, None])
                w1_25 = torch.where(is_r02, m1rs25_gpu[r_sub[:, None], vs_c] * (1.0 - w15_gpu[r_sub])[:, None, None, None], m1r[r_sub, :, 15:][:, None])
                w0_25 = torch.where(is_r02, m0rs25_gpu[r_sub[:, None], vs_c], m0r[r_sub, :, 15:][:, None])
                p_c = (pr1 * w1_15).sum(-1) / ((pr1 * w0_15).sum(-1) + 1e-4) + (pr2 * w1_25).sum(-1) / ((pr2 * w0_25).sum(-1) + 1e-4)
                p_l.append(p_c)
            out[i:i+len(sub)] = torch.cat(p_l, 1).cpu().numpy()
    del m, ck
    torch.cuda.empty_cache()
    print(f'Done {os.path.basename(path)} ({time.time()-t0:.1f}s)', flush=True)
    return out

mg_models = [
    'LE8ATK40X_MS_s300_last.pt',
    'LE8FTK40X_MS_s96_last.pt',
    'LE8FTK40_s197_last.pt',
    'LE8FTK40_s300_last.pt',
    'LE8V2TK40_s96_last.pt',
    'LE8V2TK40_s197_last.pt',
    'LE8V2TK40X_s96_last.pt',
]
tcn_models = [
    'LE8TCNATK40_s300_last.pt',
    'LE8TCNATK40_s300.pt',
    'LE8FTCNATK40_s300_last.pt',
    'LE8V2TCNATK40_s300_last.pt',
]
lru_models = [
    'LE8LRUTK40_s300_last.pt',
    'LE8LRUTK40_s300.pt',
    'LE8FLRUTK40_s300_last.pt',
    'LE8V2LRUTK40_s300_last.pt',
]

p_mg = np.zeros((len(X), L, 2), np.float32)
for m in mg_models:
    p_mg += predict_train('/workspace/cx/runs/' + m) / len(mg_models)

p_tcn = np.zeros((len(X), L, 2), np.float32)
for m in tcn_models:
    p_tcn += predict_train('/workspace/cx/runs/' + m) / len(tcn_models)

p_lru = np.zeros((len(X), L, 2), np.float32)
for m in lru_models:
    p_lru += predict_train('/workspace/cx/runs/' + m) / len(lru_models)

p_tk40_ens = 0.65 * p_mg + 0.15 * p_tcn + 0.20 * p_lru
del p_mg, p_tcn, p_lru

tchA_base_path = '/dev/shm/train_tchE8ATK.npy' if os.path.exists('/dev/shm/train_tchE8ATK.npy') else '/workspace/cx/data/train_tchE8ATK.npy'
tchB_base_path = '/dev/shm/train_tchLTA.npy' if os.path.exists('/dev/shm/train_tchLTA.npy') else '/workspace/cx/data/train_tchLTA.npy'

tchA = np.asarray(np.load(tchA_base_path), np.float32)
tchG4A_tr = (0.65 * tchA + 0.35 * p_tk40_ens).astype(np.float16)
del tchA
np.save('/dev/shm/train_tchG4A_oof.npy', tchG4A_tr)
del tchG4A_tr

tchB = np.asarray(np.load(tchB_base_path), np.float32)
tchG4B_tr = (0.65 * tchB + 0.35 * p_tk40_ens).astype(np.float16)
del tchB, p_tk40_ens
np.save('/dev/shm/train_tchG4B_oof.npy', tchG4B_tr)
del tchG4B_tr

print(f'Saved /dev/shm/train_tchG4A_oof.npy and /dev/shm/train_tchG4B_oof.npy in {time.time()-t0:.1f}s!', flush=True)
