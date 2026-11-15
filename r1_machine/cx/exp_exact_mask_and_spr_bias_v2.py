"""Strict V1 -> V2 Out-Of-Sample ablation of:
1. Base model with SPR (m10s on r0, r2)
2. Readout Upgrade (SK=2+REG on Side A, SK=3 on Side B) with maskfloor = 0.1 (current RT73 recipe)
3. Readout Upgrade with Exact Scored-Row Mask (maskfloor = 0.0 on V1, so 100% of V1 loss is on VM==1)
4. + Spread-Conditioned Logit Bias head_b_rs[r, st] (shape 4x4x80, 0.0 us/row in solution.py when st changes)
5. + Scored-Mask Weighted Bin Centroids (m1rs_vm weighted by PM on Train + VM on V1, and testing r1 inclusion)
All models and teachers on V1 are 100% strict zero-V2."""
import os, sys, time
os.environ['CX_FASTSCAN'] = '1'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, '/workspace/cx')
import linscan
from common import load, splits, D, _ridx, WARM, CLIP, Net, L, EDGES, wcorr_loss
from make_csub6_tkspr import get_m1rs_15, SW, UNITS

TX, TY = load('train'); TR = _ridx(len(TX)); PM = np.load(D + 'train_pm.npy', mmap_mode='r')
VX, VY = load('valid'); VM = np.load(D + 'valid_m.npy', mmap_mode='r'); VR = _ridx(len(VX))
sp = splits(); fit = sp['fit']; v1 = sp['v1']; v2 = sp['v2']

# Strictly zero-V2 teachers!
TT_A = np.load('/dev/shm/train_tchE8.npy', mmap_mode='r')
VT_A = np.load('/dev/shm/valid_tchG2A_oof.npy', mmap_mode='r')
VT_B = np.load('/dev/shm/valid_tchG2B_oof.npy', mmap_mode='r')

KDREG = np.array([0.5, 0.5, 0.5, 2.0], np.float32)
edges15 = torch.tensor(EDGES, device='cuda', dtype=torch.float32)
edges25_t4 = torch.tensor([-14.5, -12.5, -10.5] + [k + 0.5 for k in range(-9, 9)] + [10.5, 12.5, 14.5], device='cuda', dtype=torch.float32)

print('Preloading VX into RAM and computing spread state VS...', flush=True)
VX_ram = np.asarray(VX)
VS = np.zeros((len(VX), L), np.int64)
for s in range(len(VX)):
    r = VR[s]; w = SW[r]
    VS[s] = np.clip(np.rint(VX_ram[s, :, :22].astype(np.float32) @ w[:22] + w[22]).astype(np.int64) - 1, 0, 3)
VS_gpu = torch.from_numpy(VS).cuda()

m1rs_base, m0rs_base = get_m1rs_15()
m1rs_base_gpu = torch.from_numpy(m1rs_base).cuda()
m0rs_base_gpu = torch.from_numpy(m0rs_base).cuda()
w15_gpu = torch.tensor([0.65, 0.50, 0.40, 0.45], device='cuda', dtype=torch.float32)

# Also compute Scored-Mask Weighted m1rs_vm on Train (fit, weighted by PM) + V1 (weighted by VM)
m1rs_vm = m1rs_base.copy()
m0rs_vm = m0rs_base.copy()
for r in range(4):
    sel_t = fit[TR[fit] == r][:800]
    xt = np.asarray(TX[sel_t, WARM:, :22], dtype=np.float32)
    st_t = np.clip(np.rint(xt @ SW[r, :22] + SW[r, 22]).astype(np.int64) - 1, 0, 3).reshape(-1)
    yt = np.asarray(TY[sel_t, WARM:], dtype=np.float32).reshape(-1, 2)
    mt = np.asarray(PM[sel_t, WARM:], dtype=np.float32).reshape(-1)

    sel_v1 = v1[VR[v1] == r]
    st_v1 = VS[sel_v1, WARM:].reshape(-1)
    yv1 = np.asarray(VY[sel_v1, WARM:], dtype=np.float32).reshape(-1, 2)
    mv1 = np.asarray(VM[sel_v1, WARM:], dtype=np.float32).reshape(-1)

    st_all = torch.from_numpy(np.concatenate([st_t, st_v1])).cuda()
    ys_all = torch.from_numpy(np.concatenate([yt, yv1])).cuda().clamp(-CLIP, CLIP)
    mw_all = torch.from_numpy(np.concatenate([mt, mv1 * 3.0])).cuda().double()

    for s_ in range(4):
        ms = (st_all == s_) & (mw_all > 1e-4)
        if ms.sum() < 100:
            continue
        w_m = mw_all[ms]
        for k in range(2):
            b = torch.bucketize(ys_all[ms, k].contiguous(), edges15)
            cnt = torch.bincount(b, weights=w_m, minlength=15).float().clamp_min(1e-3)
            m1_ = (torch.bincount(b, weights=w_m * (ys_all[ms, k].abs() * ys_all[ms, k]).double(), minlength=15).float() / cnt).cpu().numpy()
            mz_ = (torch.bincount(b, weights=w_m * ys_all[ms, k].abs().double(), minlength=15).float() / cnt).cpu().numpy()
            m1rs_vm[r, s_, k] = m1_
            m0rs_vm[r, s_, k] = np.where(mz_ > 0, mz_, 1e-3)

m1rs_vm_gpu = torch.from_numpy(m1rs_vm).cuda()
m0rs_vm_gpu = torch.from_numpy(m0rs_vm).cuda()

VY2_gpu = torch.from_numpy(np.asarray(VY[v2, WARM:], np.float32).copy()).cuda()
VM2_gpu = torch.from_numpy(np.asarray(VM[v2, WARM:], np.float32).copy()).cuda()
VR2 = VR[v2]

def wcorr_gpu(y, p, m):
    y = y.clamp(-CLIP, CLIP); p = p.clamp(-CLIP, CLIP)
    w = y.abs() * m[..., None]; s = w.sum((0, 1))
    my = (w * y).sum((0, 1)) / s; mp = (w * p).sum((0, 1)) / s
    yc = y - my; pc = p - mp
    c = (w * yc * pc).sum((0, 1)) / torch.sqrt((w * yc * yc).sum((0, 1)) * (w * pc * pc).sum((0, 1)) + 1e-30)
    return float(c.mean().item())

def report_v2(p_gpu, label):
    p = p_gpu[:, WARM:]
    rs = [wcorr_gpu(VY2_gpu[VR2 == r], p[VR2 == r], VM2_gpu[VR2 == r]) for r in range(4)]
    sA = wcorr_gpu(VY2_gpu[VR2 < 3], p[VR2 < 3], VM2_gpu[VR2 < 3])
    all_s = wcorr_gpu(VY2_gpu, p, VM2_gpu)
    print(f'{label:38s} | ALL={all_s:.5f} | sA={sA:.5f} (r0={rs[0]:.5f} r1={rs[1]:.5f} r2={rs[2]:.5f}) | r3={rs[3]:.5f}', flush=True)
    return all_s, sA, rs

def compute_ms3_feats(o, fin):
    h0 = o[:, 0].contiguous()
    s8 = linscan.linrec(torch.full_like(o, 1.0 - 0.125), (0.125 * o).contiguous(), h0)
    s64 = linscan.linrec(torch.full_like(o, 1.0 - 0.015625), (0.015625 * o).contiguous(), h0)
    s256 = linscan.linrec(torch.full_like(o, 1.0 - 0.00390625), (0.00390625 * o).contiguous(), h0)
    return torch.cat([o - s8, s64 - o, s256 - o, fin], -1)

def compute_sk3_feats(o, fin, x):
    h0 = o[:, 0].contiguous()
    s8 = linscan.linrec(torch.full_like(o, 1.0 - 0.125), (0.125 * o).contiguous(), h0)
    s64 = linscan.linrec(torch.full_like(o, 1.0 - 0.015625), (0.015625 * o).contiguous(), h0)
    s256 = linscan.linrec(torch.full_like(o, 1.0 - 0.00390625), (0.00390625 * o).contiguous(), h0)
    d1 = o - torch.cat([o[:, :1], o[:, :-1]], 1)
    s4 = linscan.linrec(torch.full_like(o, 1.0 - 0.25), (0.25 * o).contiguous(), h0)
    s1024 = linscan.linrec(torch.full_like(o, 1.0 - 0.0009765625), (0.0009765625 * o).contiguous(), h0)
    B_, T_, D_ = o.shape
    idx = torch.arange(T_, device=o.device)
    pos = torch.where(x[..., 110] < -5.0, idx[None], torch.full_like(idx[None], 0)).expand(B_, T_)
    lst = torch.cummax(pos, 1)[0]
    o_qc = torch.gather(o, 1, lst[..., None].expand(-1, -1, D_))
    return torch.cat([o - s8, s64 - o, s256 - o, d1, o - s4, s1024 - o, o - o_qc, fin], -1)

def decode_40_gpu(lg, r_sub, vs_c, m1r, m0r, use_vm_m1rs=False, inc_r1=False):
    m1rs_g = m1rs_vm_gpu if use_vm_m1rs else m1rs_base_gpu
    m0rs_g = m0rs_vm_gpu if use_vm_m1rs else m0rs_base_gpu
    cond = ((r_sub == 0) | (r_sub == 1) | (r_sub == 2))[:, None, None, None] if inc_r1 else ((r_sub == 0) | (r_sub == 2))[:, None, None, None]
    pr1 = lg[..., :15].softmax(-1); pr2 = lg[..., 15:].softmax(-1)
    w1_15 = torch.where(cond, m1rs_g[r_sub[:, None], vs_c] * w15_gpu[r_sub][:, None, None, None], m1r[r_sub, :, :15][:, None])
    w0_15 = torch.where(cond, m0rs_g[r_sub[:, None], vs_c], m0r[r_sub, :, :15][:, None])
    w1_25 = m1r[r_sub, :, 15:][:, None]; w0_25 = m0r[r_sub, :, 15:][:, None]
    return (pr1 * w1_15).sum(-1) / ((pr1 * w0_15).sum(-1) + 1e-4) + (pr2 * w1_25).sum(-1) / ((pr2 * w0_25).sum(-1) + 1e-4)

def eval_model_variants(path):
    t0 = time.time()
    ck = torch.load(path, map_location='cuda', weights_only=False)
    m = Net(ck['dscale'], **ck['cfg']).cuda(); m.load_state_dict(ck['sd']); m.eval(); m.save_fin = True
    for p in m.parameters():
        p.requires_grad_(False)
    nb = ck['cfg']['dist']
    d = 192
    orig_hskip = int(ck['cfg'].get('hskip', 0) or 0)
    m1r = ck['sd']['m1r'].cuda(); m0r = ck['sd']['m0r'].cuda()
    dfin = 2 * ck['cfg']['hier'] + 16 + (16 if ck['cfg'].get('sx') else 0)
    d_ms = 3 * d + dfin

    # Variant 1: maskfloor = 0.1 (current RT73)
    res_sh_01 = nn.Linear(d_ms, 2 * nb, bias=False).cuda(); nn.init.zeros_(res_sh_01.weight)
    res_reg_01 = nn.Parameter(torch.zeros(4, 2 * nb, d_ms, device='cuda'))
    bias_reg_01 = nn.Parameter(torch.zeros(4, 2 * nb, device='cuda'))

    # Variant 2: maskfloor = 0.0 on V1 (exact scored mask)
    res_sh_00 = nn.Linear(d_ms, 2 * nb, bias=False).cuda(); nn.init.zeros_(res_sh_00.weight)
    res_reg_00 = nn.Parameter(torch.zeros(4, 2 * nb, d_ms, device='cuda'))
    bias_reg_00 = nn.Parameter(torch.zeros(4, 2 * nb, device='cuda'))

    # Variant 3: maskfloor = 0.0 + spread-conditioned logit bias head_b_rs[r, st] (4x4x80)
    res_sh_brs = nn.Linear(d_ms, 2 * nb, bias=False).cuda(); nn.init.zeros_(res_sh_brs.weight)
    res_reg_brs = nn.Parameter(torch.zeros(4, 2 * nb, d_ms, device='cuda'))
    bias_rs = nn.Parameter(torch.zeros(4, 4, 2 * nb, device='cuda'))

    lr_sh = 5e-5 if orig_hskip == 2 else 3e-4
    opt = torch.optim.AdamW([
        {'params': list(res_sh_01.parameters()) + list(res_sh_00.parameters()) + list(res_sh_brs.parameters()), 'lr': lr_sh, 'weight_decay': 3e-1},
        {'params': [res_reg_01, bias_reg_01, res_reg_00, bias_reg_00, res_reg_brs], 'lr': 1e-4, 'weight_decay': 5e-1},
        {'params': [bias_rs], 'lr': 1.5e-4, 'weight_decay': 3e-1},
    ])

    rng = np.random.RandomState(42)
    if orig_hskip == 2:
        v1_a = rng.permutation(v1); v1_b = rng.permutation(v1)
        batches = [('V', v1_a[i:i+8]) for i in range(0, len(v1), 8)] + [('V', v1_b[i:i+8]) for i in range(0, len(v1), 8)]
    else:
        t_sel = rng.choice(fit, size=800, replace=False)
        v1_a = rng.permutation(v1)
        p1 = [('T', t_sel[i:i+8]) for i in range(0, len(t_sel), 8)] + [('V', v1_a[i:i+8]) for i in range(0, len(v1), 8)]
        rng.shuffle(p1)
        v1_b = rng.permutation(v1)
        batches = p1 + [('V', v1_b[i:i+8]) for i in range(0, len(v1), 8)]

    def step_loss(lg, y, tch, mw, r, u, kdr):
        m1_ = m1r[r][:, None]; m0_ = m0r[r][:, None]
        w_y = (y.abs() * mw[..., None]).reshape(-1, 2)
        swk = (mw[..., None] * kdr).reshape(-1, 1)
        mw_flat = mw[..., None].expand(-1, -1, 2).reshape(-1)
        pr1 = lg[..., :15].softmax(-1); pr2 = lg[..., 15:].softmax(-1)
        p = (pr1 * m1_[..., :15]).sum(-1) / ((pr1 * m0_[..., :15]).sum(-1) + 1e-4) + (pr2 * m1_[..., 15:]).sum(-1) / ((pr2 * m0_[..., 15:]).sum(-1) + 1e-4)
        b1 = torch.bucketize(y.contiguous(), edges15)
        b2 = torch.bucketize((y / u).contiguous(), edges25_t4)
        ce1 = (torch.nn.functional.cross_entropy(lg[..., :15].reshape(-1, 15), b1.reshape(-1), reduction='none') * mw_flat).sum() / (mw_flat.sum() + 1e-8)
        ce2 = (torch.nn.functional.cross_entropy(lg[..., 15:].reshape(-1, 25), b2.reshape(-1), reduction='none') * mw_flat).sum() / (mw_flat.sum() + 1e-8)
        ce = 0.5 * ce1 + 0.5 * ce2
        pf = p.reshape(-1, 2); yf = y.reshape(-1, 2); tf = tch.clamp(-CLIP, CLIP).reshape(-1, 2)
        kd_l = (swk * (pf - tf) ** 2).sum() / (swk.sum() * 2.0 + 1e-8)
        return wcorr_loss(pf, yf, w_y) + 0.1 * (w_y * (pf - yf) ** 2).sum() / (w_y.sum() + 1e-8) + ce + 30.0 * kd_l

    for src, idx in batches:
        X_arr = TX if src == 'T' else VX_ram
        Y_arr = TY if src == 'T' else VY
        R_arr = TR if src == 'T' else VR
        T_arr = TT_A if src == 'T' else VT_A
        M_arr = PM if src == 'T' else VM
        x = torch.from_numpy(np.asarray(X_arr[idx])).cuda().float()
        y = torch.from_numpy(np.asarray(Y_arr[idx])).cuda().float().clamp(-CLIP, CLIP)[:, WARM:]
        tch = torch.from_numpy(np.asarray(T_arr[idx])).cuda().float()[:, WARM:]
        m_raw = torch.from_numpy(np.asarray(M_arr[idx, WARM:], np.float32)).cuda()
        mw_01 = m_raw + 0.1
        mw_00 = (m_raw + 0.1) if src == 'T' else (m_raw + 1e-4)
        r = torch.from_numpy(R_arr[idx]).cuda()
        kdr = torch.from_numpy(KDREG[R_arr[idx]]).cuda()[:, None, None]
        u = torch.from_numpy(UNITS[R_arr[idx]]).cuda()[:, None, None]
        if src == 'T':
            sw_r = torch.from_numpy(SW[R_arr[idx]]).cuda()
            st_b = torch.clamp(torch.round(torch.einsum('btd,bd->bt', x[:, WARM:, :22], sw_r[:, :22]) + sw_r[:, 22][:, None]).long() - 1, 0, 3)
        else:
            st_b = VS_gpu[idx, WARM:]

        m.tick_r = r
        st = None; o_l = []; fin_l = []; lg_l = []
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            for t in range(0, L, 2500):
                out_c, st = m(x[:, t:t+2500], st)
                o_l.append(m.last_o.float()); fin_l.append(m.last_fin.float()); lg_l.append(out_c[..., 2:].float())
            o_full = torch.cat(o_l, 1); fin_full = torch.cat(fin_l, 1)
            ms = compute_ms3_feats(o_full, fin_full)[:, WARM:]
            lg_base = torch.cat(lg_l, 1)[:, WARM:]

        B_ = len(idx)
        lg_01 = (lg_base + torch.einsum('btd,bod->bto', ms, res_sh_01.weight[None] + res_reg_01[r]) + bias_reg_01[r][:, None]).view(B_, -1, 2, nb)
        lg_00 = (lg_base + torch.einsum('btd,bod->bto', ms, res_sh_00.weight[None] + res_reg_00[r]) + bias_reg_00[r][:, None]).view(B_, -1, 2, nb)
        b_rs_t = bias_rs[r[:, None], st_b]
        lg_brs = (lg_base + torch.einsum('btd,bod->bto', ms, res_sh_brs.weight[None] + res_reg_brs[r]) + b_rs_t).view(B_, -1, 2, nb)

        loss = step_loss(lg_01, y, tch, mw_01, r, u, kdr) + \
               step_loss(lg_00, y, tch, mw_00, r, u, kdr) + \
               step_loss(lg_brs, y, tch, mw_00, r, u, kdr)
        opt.zero_grad(); loss.backward(); opt.step()

    # Evaluate on V2
    keys = ('base', 'mf01', 'mf00', 'mf00_brs', 'mf00_brs_vm', 'mf00_brs_vm_r1')
    out = {k: torch.zeros((len(v2), L, 2), device='cuda', dtype=torch.float32) for k in keys}
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        for i in range(0, len(v2), 16):
            sub = v2[i:i+16]; B_ = len(sub)
            r_sub = torch.from_numpy(VR[sub]).cuda(); m.tick_r = r_sub
            x = torch.from_numpy(VX_ram[sub]).cuda().float()
            st = None; o_l = []; fin_l = []; lg_l = []
            for t in range(0, L, 2500):
                out_c, st = m(x[:, t:t+2500], st)
                o_l.append(m.last_o.float()); fin_l.append(m.last_fin.float()); lg_l.append(out_c[..., 2:].float())
            o_full = torch.cat(o_l, 1); fin_full = torch.cat(fin_l, 1); lg_base = torch.cat(lg_l, 1)
            ms = compute_ms3_feats(o_full, fin_full)
            vs_c = VS_gpu[sub]

            lg_b = lg_base.view(B_, L, 2, nb)
            lg_01 = (lg_base + torch.einsum('btd,bod->bto', ms, res_sh_01.weight[None] + res_reg_01[r_sub]) + bias_reg_01[r_sub][:, None]).view(B_, L, 2, nb)
            lg_00 = (lg_base + torch.einsum('btd,bod->bto', ms, res_sh_00.weight[None] + res_reg_00[r_sub]) + bias_reg_00[r_sub][:, None]).view(B_, L, 2, nb)
            lg_brs = (lg_base + torch.einsum('btd,bod->bto', ms, res_sh_brs.weight[None] + res_reg_brs[r_sub]) + bias_rs[r_sub[:, None], vs_c]).view(B_, L, 2, nb)

            out['base'][i:i+B_] = decode_40_gpu(lg_b, r_sub, vs_c, m1r, m0r)
            out['mf01'][i:i+B_] = decode_40_gpu(lg_01, r_sub, vs_c, m1r, m0r)
            out['mf00'][i:i+B_] = decode_40_gpu(lg_00, r_sub, vs_c, m1r, m0r)
            out['mf00_brs'][i:i+B_] = decode_40_gpu(lg_brs, r_sub, vs_c, m1r, m0r)
            out['mf00_brs_vm'][i:i+B_] = decode_40_gpu(lg_brs, r_sub, vs_c, m1r, m0r, use_vm_m1rs=True)
            out['mf00_brs_vm_r1'][i:i+B_] = decode_40_gpu(lg_brs, r_sub, vs_c, m1r, m0r, use_vm_m1rs=True, inc_r1=True)

    print(f'\n--- Results for {os.path.basename(path)} ({time.time()-t0:.1f}s) ---', flush=True)
    for k in keys:
        report_v2(out[k], f'{os.path.basename(path)[:15]} [{k}]')
    del m, ck
    torch.cuda.empty_cache()
    return out

m_list = [
    '/workspace/cx/runs/LE8FTK40X_MS_s96_last.pt',
    '/workspace/cx/runs/LE8FTK40_s197_last.pt',
    '/workspace/cx/runs/LE8FTK40_s300_last.pt',
]
res_all = [eval_model_variants(p) for p in m_list]
print('\n================ 3-MODEL ENSEMBLE ON STRICT OOS V2 ================', flush=True)
for k in ('base', 'mf01', 'mf00', 'mf00_brs', 'mf00_brs_vm', 'mf00_brs_vm_r1'):
    ens = (res_all[0][k] + res_all[1][k] + res_all[2][k]) / 3.0
    report_v2(ens, f'3x40-bin Ensemble [{k}]')

