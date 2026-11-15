"""Test on strict OOS V2 (including r3-noc1):
1. Does post-hoc SK=3 (upgrade_side_b_sk3) help or hurt an already end-to-end trained hskip=2 model (LE8FTK40X_MS_s96) on r3 and r3-noc1?
2. Does full-network 3-epoch F-step on V1 with maskfloor=0.0 beat maskfloor=0.1 on Dual-Grid 40-bin models?"""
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
LTC = np.load(D + 'lt_cluster_valid.npy')

TT_B = np.load('/dev/shm/train_tchLTA.npy', mmap_mode='r')
VT_B = np.load('/dev/shm/valid_tchG2B_oof.npy', mmap_mode='r')
edges15 = torch.tensor(EDGES, device='cuda', dtype=torch.float32)
edges25_t4 = torch.tensor([-14.5, -12.5, -10.5] + [k + 0.5 for k in range(-9, 9)] + [10.5, 12.5, 14.5], device='cuda', dtype=torch.float32)

VX_ram = np.asarray(VX)
VY2_gpu = torch.from_numpy(np.asarray(VY[v2, WARM:], np.float32).copy()).cuda()
VM2_gpu = torch.from_numpy(np.asarray(VM[v2, WARM:], np.float32).copy()).cuda()
VR2 = VR[v2]
LTC2 = LTC[v2]

def wcorr_gpu(y, p, m):
    y = y.clamp(-CLIP, CLIP); p = p.clamp(-CLIP, CLIP)
    w = y.abs() * m[..., None]; s = w.sum((0, 1))
    my = (w * y).sum((0, 1)) / s; mp = (w * p).sum((0, 1)) / s
    yc = y - my; pc = p - mp
    c = (w * yc * pc).sum((0, 1)) / torch.sqrt((w * yc * yc).sum((0, 1)) * (w * pc * pc).sum((0, 1)) + 1e-30)
    return float(c.mean().item())

def report_r3_v2(p_gpu, label):
    p = p_gpu[:, WARM:]
    m_r3 = (VR2 == 3)
    m_noc1 = (VR2 == 3) & (LTC2 != 1)
    c0 = (VR2 == 3) & (LTC2 == 0)
    c1 = (VR2 == 3) & (LTC2 == 1)
    c2 = (VR2 == 3) & (LTC2 == 2)
    s_r3 = wcorr_gpu(VY2_gpu[m_r3], p[m_r3], VM2_gpu[m_r3])
    s_noc1 = wcorr_gpu(VY2_gpu[m_noc1], p[m_noc1], VM2_gpu[m_noc1])
    s_c0 = wcorr_gpu(VY2_gpu[c0], p[c0], VM2_gpu[c0])
    s_c1 = wcorr_gpu(VY2_gpu[c1], p[c1], VM2_gpu[c1])
    s_c2 = wcorr_gpu(VY2_gpu[c2], p[c2], VM2_gpu[c2])
    print(f'{label:36s} | r3={s_r3:.5f} | r3-noc1={s_noc1:.5f} (c0={s_c0:.5f} c1={s_c1:.5f} c2={s_c2:.5f})', flush=True)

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

def compute_extra4_feats(o, x):
    """Only the 4 NEW blocks in SK=3 that are not already in SK=2: [d1, o - s4, s1024 - o, o - o_qc] of dim 4*d."""
    h0 = o[:, 0].contiguous()
    d1 = o - torch.cat([o[:, :1], o[:, :-1]], 1)
    s4 = linscan.linrec(torch.full_like(o, 1.0 - 0.25), (0.25 * o).contiguous(), h0)
    s1024 = linscan.linrec(torch.full_like(o, 1.0 - 0.0009765625), (0.0009765625 * o).contiguous(), h0)
    B_, T_, D_ = o.shape
    idx = torch.arange(T_, device=o.device)
    pos = torch.where(x[..., 110] < -5.0, idx[None], torch.full_like(idx[None], 0)).expand(B_, T_)
    lst = torch.cummax(pos, 1)[0]
    o_qc = torch.gather(o, 1, lst[..., None].expand(-1, -1, D_))
    return torch.cat([d1, o - s4, s1024 - o, o - o_qc], -1)

def test_sk3_on_v2(path):
    ck = torch.load(path, map_location='cuda', weights_only=False)
    m = Net(ck['dscale'], **ck['cfg']).cuda(); m.load_state_dict(ck['sd']); m.eval(); m.save_fin = True
    for p in m.parameters(): p.requires_grad_(False)
    nb = ck['cfg']['dist']
    d = 192
    orig_hskip = int(ck['cfg'].get('hskip', 0) or 0)
    m1r = ck['sd']['m1r'].cuda(); m0r = ck['sd']['m0r'].cuda()
    dfin = 2 * ck['cfg']['hier'] + 16 + (16 if ck['cfg'].get('sx') else 0)
    d_sk3 = 7 * d + dfin

    res_01 = nn.Linear(d_sk3, 2 * nb, bias=False).cuda(); nn.init.zeros_(res_01.weight)
    res_00 = nn.Linear(d_sk3, 2 * nb, bias=False).cuda(); nn.init.zeros_(res_00.weight)
    res_ex4 = nn.Linear(4 * d, 2 * nb, bias=False).cuda(); nn.init.zeros_(res_ex4.weight)

    lr_b = 1.5e-4 if orig_hskip == 2 else 3e-4
    opt = torch.optim.AdamW([
        {'params': res_01.parameters(), 'lr': lr_b, 'weight_decay': 3e-1},
        {'params': res_00.parameters(), 'lr': lr_b, 'weight_decay': 3e-1},
        {'params': res_ex4.parameters(), 'lr': 1e-4, 'weight_decay': 5e-1},
    ])

    rng = np.random.RandomState(42)
    t_cand = fit[TR[fit] == 3]
    v_cand = v1[VR[v1] == 3]
    t_sel = rng.choice(t_cand, size=min(len(t_cand), 400 if orig_hskip == 2 else 600), replace=False)
    p1 = [('T', t_sel[i:i+8]) for i in range(0, len(t_sel), 8)] + [('V', v_cand[i:i+8]) for i in range(0, len(v_cand), 8)]
    rng.shuffle(p1)
    v1_shuf = rng.permutation(v_cand); v2_shuf = rng.permutation(v_cand)
    batches = p1 + [('V', v1_shuf[i:i+8]) for i in range(0, len(v_cand), 8)] + [('V', v2_shuf[i:i+8]) for i in range(0, len(v_cand), 8)]

    def step_loss(lg, y, tch, mw, r, u):
        m1_ = m1r[r][:, None]; m0_ = m0r[r][:, None]
        w_y = (y.abs() * mw[..., None]).reshape(-1, 2)
        swk = (mw[..., None] * 2.0).reshape(-1, 1)
        mw_flat = mw[..., None].expand(-1, -1, 2).reshape(-1)
        pr1 = lg[..., :15].softmax(-1); pr2 = lg[..., 15:].softmax(-1)
        p = (pr1 * m1_[..., :15]).sum(-1) / ((pr1 * m0_[..., :15]).sum(-1) + 1e-4) + (pr2 * m1_[..., 15:]).sum(-1) / ((pr2 * m0_[..., 15:]).sum(-1) + 1e-4)
        b1 = torch.bucketize(y.contiguous(), edges15)
        b2 = torch.bucketize((y / u).contiguous(), edges25_t4)
        ce1 = (torch.nn.functional.cross_entropy(lg[..., :15].reshape(-1, 15), b1.reshape(-1), reduction='none') * mw_flat).sum() / (mw_flat.sum() + 1e-8)
        ce2 = (torch.nn.functional.cross_entropy(lg[..., 15:].reshape(-1, 25), b2.reshape(-1), reduction='none') * mw_flat).sum() / (mw_flat.sum() + 1e-8)
        ce = 0.5 * ce1 + 0.5 * ce2
        pf = p.reshape(-1, 2); yf = y.reshape(-1, 2); tf = tch.clamp(-CLIP, CLIP).reshape(-1, 2)
        return wcorr_loss(pf, yf, w_y) + 0.1 * (w_y * (pf - yf) ** 2).sum() / (w_y.sum() + 1e-8) + ce + 30.0 * (swk * (pf - tf) ** 2).mean()

    for src, idx in batches:
        X_arr = TX if src == 'T' else VX_ram
        Y_arr = TY if src == 'T' else VY
        R_arr = TR if src == 'T' else VR
        T_arr = TT_B if src == 'T' else VT_B
        M_arr = PM if src == 'T' else VM
        x = torch.from_numpy(np.asarray(X_arr[idx])).cuda().float()
        y = torch.from_numpy(np.asarray(Y_arr[idx])).cuda().float().clamp(-CLIP, CLIP)[:, WARM:]
        tch = torch.from_numpy(np.asarray(T_arr[idx])).cuda().float()[:, WARM:]
        m_raw = torch.from_numpy(np.asarray(M_arr[idx, WARM:], np.float32)).cuda()
        mw_01 = m_raw + 0.1
        mw_00 = (m_raw + 0.1) if src == 'T' else m_raw
        r = torch.from_numpy(R_arr[idx]).cuda()
        u = torch.from_numpy(UNITS[R_arr[idx]]).cuda()[:, None, None]
        m.tick_r = r
        st = None; o_l = []; fin_l = []; lg_l = []
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            for t in range(0, L, 2500):
                out_c, st = m(x[:, t:t+2500], st)
                o_l.append(m.last_o.float()); fin_l.append(m.last_fin.float()); lg_l.append(out_c[..., 2:].float())
            o_full = torch.cat(o_l, 1); fin_full = torch.cat(fin_l, 1)
            sk3 = compute_sk3_feats(o_full, fin_full, x)[:, WARM:]
            ex4 = sk3[..., 3*d:7*d]
            lg_base = torch.cat(lg_l, 1)[:, WARM:]

        B_ = len(idx)
        loss = step_loss((lg_base + res_01(sk3)).view(B_, -1, 2, nb), y, tch, mw_01, r, u) + \
               step_loss((lg_base + res_00(sk3)).view(B_, -1, 2, nb), y, tch, mw_00, r, u) + \
               step_loss((lg_base + res_ex4(ex4)).view(B_, -1, 2, nb), y, tch, mw_00, r, u)
        opt.zero_grad(); loss.backward(); opt.step()

    out = {k: torch.zeros((len(v2), L, 2), device='cuda', dtype=torch.float32) for k in ('base', 'sk3_mf01', 'sk3_mf00', 'ex4_mf00')}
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
            sk3 = compute_sk3_feats(o_full, fin_full, x)
            ex4 = sk3[..., 3*d:7*d]
            m1_ = m1r[r_sub][:, None]; m0_ = m0r[r_sub][:, None]
            for k, lg_v in (('base', lg_base), ('sk3_mf01', lg_base + res_01(sk3)), ('sk3_mf00', lg_base + res_00(sk3)), ('ex4_mf00', lg_base + res_ex4(ex4))):
                lg_r = lg_v.view(B_, L, 2, nb)
                pr1 = lg_r[..., :15].softmax(-1); pr2 = lg_r[..., 15:].softmax(-1)
                out[k][i:i+B_] = (pr1 * m1_[..., :15]).sum(-1) / ((pr1 * m0_[..., :15]).sum(-1) + 1e-4) + (pr2 * m1_[..., 15:]).sum(-1) / ((pr2 * m0_[..., 15:]).sum(-1) + 1e-4)

    print(f'\n--- Side B SK=3 Test for {os.path.basename(path)} ---', flush=True)
    for k in ('base', 'sk3_mf01', 'sk3_mf00', 'ex4_mf00'):
        report_r3_v2(out[k], f'{os.path.basename(path)[:16]} [{k}]')
    return out

o1 = test_sk3_on_v2('/workspace/cx/runs/LE8FTK40X_MS_s96_last.pt')
o2 = test_sk3_on_v2('/workspace/cx/runs/LE8FTK40_s197_last.pt')
o3 = test_sk3_on_v2('/workspace/cx/runs/LE8FTK40_s300_last.pt')
print('\n--- 3-Model Side B Ensemble on V2 ---', flush=True)
for k in ('base', 'sk3_mf01', 'sk3_mf00', 'ex4_mf00'):
    report_r3_v2((o1[k] + o2[k] + o3[k]) / 3.0, f'3m Ensemble [{k}]')

