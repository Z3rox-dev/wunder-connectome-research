"""Upgrade full-data production checkpoints with:
1. Side A (r0, r1, r2): SK=2 (MS-HSKIP) + Regime-Specialized Readout (head_w_r, head_b_r swapped at set_reg(r) at 0.0 us/row cost).
2. Side B (r3): SK=3 (7-block Multi-Scale + 1024-step Ultra-Slow Memory + Quote-Change Drift + Input Skip, hskip=3).
Supports upgrading both hskip=0 and hskip=2 checkpoints seamlessly."""
import os, sys
os.environ['CX_FASTSCAN'] = '1'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, '/workspace/cx')
import linscan
from common import *
from common import _ridx
from make_csub6_tkspr import get_m1rs_15

TX, TY = load('train'); TR = _ridx(len(TX)); PM = np.load(D + 'train_pm.npy', mmap_mode='r')
VX, VY = load('valid'); VM = np.load(D + 'valid_m.npy', mmap_mode='r'); VR = _ridx(len(VX))
sp = splits(); v1 = sp['v1']; v2 = sp['v2']

UNITS = np.array([0.125, 0.241, 0.469, 0.657], np.float32)
KDREG = np.array([0.5, 0.5, 0.5, 2.0], np.float32)
edges15 = torch.tensor(EDGES, device='cuda', dtype=torch.float32)
edges25_t1 = torch.tensor([k + 0.5 for k in range(-12, 12)], device='cuda', dtype=torch.float32)
edges25_t4 = torch.tensor([-14.5, -12.5, -10.5] + [k + 0.5 for k in range(-9, 9)] + [10.5, 12.5, 14.5], device='cuda', dtype=torch.float32)


def compute_ms3_feats(o, fin):
    h0 = o[:, 0].contiguous()
    s8 = linscan.linrec(torch.full_like(o, 1.0 - 0.125), (0.125 * o).contiguous(), h0)
    s64 = linscan.linrec(torch.full_like(o, 1.0 - 0.015625), (0.015625 * o).contiguous(), h0)
    s256 = linscan.linrec(torch.full_like(o, 1.0 - 0.00390625), (0.00390625 * o).contiguous(), h0)
    return torch.cat([o - s8, s64 - o, s256 - o, fin], -1)


def compute_sk3_feats(o, fin, x):
    """Exact match to SK == 3 in mgu16x.c:
    [z - s8, s64 - z, s256 - z, d1, z - s4, s1024 - z, z - z_qc, rin] of dim 7*d + dfin."""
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


def upgrade_side_a_reg(in_path, out_path, tt_path='/dev/shm/train_tchE8A.npy', vt_path='/dev/shm/valid_tchE8ARTK.npy', seed=42):
    print(f'\n=== Upgrading Side A (SK=2 + Regime-Specialized Readout): {in_path} -> {out_path} ===', flush=True)
    TT = np.load(tt_path, mmap_mode='r')
    VT = np.load(vt_path, mmap_mode='r')
    ck = torch.load(in_path, map_location='cuda', weights_only=False)
    m = Net(ck['dscale'], **ck['cfg']).cuda(); m.load_state_dict(ck['sd']); m.eval(); m.save_fin = True
    for p in m.parameters():
        p.requires_grad_(False)
    nb = ck['cfg']['dist']
    d = 192
    orig_hskip = int(ck['cfg'].get('hskip', 0) or 0)
    m1r = ck['sd']['m1r'].cuda(); m0r = ck['sd']['m0r'].cuda()
    dfin = 2 * ck['cfg']['hier'] + 16 + (16 if ck['cfg'].get('sx') else 0)
    d_ms = 3 * d + dfin

    res_sh = nn.Linear(d_ms, 2 * nb, bias=False).cuda()
    nn.init.zeros_(res_sh.weight)
    res_reg = nn.Parameter(torch.zeros(4, 2 * nb, d_ms, device='cuda'))
    bias_reg = nn.Parameter(torch.zeros(4, 2 * nb, device='cuda'))
    lr_sh = 5e-5 if orig_hskip == 2 else 3e-4
    opt = torch.optim.AdamW([
        {'params': res_sh.parameters(), 'lr': lr_sh, 'weight_decay': 3e-1},
        {'params': [res_reg, bias_reg], 'lr': 1e-4, 'weight_decay': 5e-1},
    ])
    rng = np.random.RandomState(seed)
    v_sel = np.arange(len(VX))
    if orig_hskip == 2:
        # Already trained end-to-end with hskip=2 and F-step: refine strictly on recent-period Valid
        v1_shuf = rng.permutation(v_sel)
        v2_shuf = rng.permutation(v_sel)
        batches = [('V', v1_shuf[i:i+8]) for i in range(0, len(v_sel), 8)] + \
                  [('V', v2_shuf[i:i+8]) for i in range(0, len(v_sel), 8)]
    else:
        # First warm up hskip=2 on Train+Valid, then finish on 100% recent-period Valid (F-step match)
        t_sel = rng.choice(len(TX), size=800, replace=False)
        v1_shuf = rng.permutation(v_sel)
        p1 = [('T', t_sel[i:i+8]) for i in range(0, len(t_sel), 8)] + [('V', v1_shuf[i:i+8]) for i in range(0, len(v_sel), 8)]
        rng.shuffle(p1)
        v2_shuf = rng.permutation(v_sel)
        batches = p1 + [('V', v2_shuf[i:i+8]) for i in range(0, len(v_sel), 8)]

    for src, idx in batches:
        X_arr = TX if src == 'T' else VX
        Y_arr = TY if src == 'T' else VY
        R_arr = TR if src == 'T' else VR
        T_arr = TT if src == 'T' else VT
        M_arr = PM if src == 'T' else VM
        x = torch.from_numpy(np.asarray(X_arr[idx])).cuda().float()
        y = torch.from_numpy(np.asarray(Y_arr[idx])).cuda().float().clamp(-CLIP, CLIP)[:, WARM:]
        tch = torch.from_numpy(np.asarray(T_arr[idx])).cuda().float()[:, WARM:]
        mw = torch.from_numpy(np.asarray(M_arr[idx, WARM:], np.float32) + 0.1).cuda()
        r = torch.from_numpy(R_arr[idx]).cuda()
        kdr = torch.from_numpy(KDREG[R_arr[idx]]).cuda()[:, None, None]
        u = torch.from_numpy(UNITS[R_arr[idx]]).cuda()[:, None, None]
        m.tick_r = r
        st = None; o_l = []; fin_l = []; lg_l = []
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            for t in range(0, L, 2500):
                out_c, st = m(x[:, t:t+2500], st)
                o_l.append(m.last_o.float()); fin_l.append(m.last_fin.float()); lg_l.append(out_c[..., 2:].float())
            o_full = torch.cat(o_l, 1); fin_full = torch.cat(fin_l, 1)
            ms = compute_ms3_feats(o_full, fin_full)[:, WARM:]
            lg_base = torch.cat(lg_l, 1)[:, WARM:]
        w_r = res_sh.weight[None] + res_reg[r]
        lg = (lg_base + torch.einsum('btd,bod->bto', ms, w_r) + bias_reg[r][:, None]).view(len(idx), -1, 2, nb)
        m1_ = m1r[r][:, None]; m0_ = m0r[r][:, None]
        w_y = (y.abs() * mw[..., None]).reshape(-1, 2)
        swk = (mw[..., None] * kdr).reshape(-1, 1)
        mw_flat = mw[..., None].expand(-1, -1, 2).reshape(-1)
        if nb == 40:
            pr1 = lg[..., :15].softmax(-1); pr2 = lg[..., 15:].softmax(-1)
            p = (pr1 * m1_[..., :15]).sum(-1) / ((pr1 * m0_[..., :15]).sum(-1) + 1e-4) + (pr2 * m1_[..., 15:]).sum(-1) / ((pr2 * m0_[..., 15:]).sum(-1) + 1e-4)
            b1 = torch.bucketize(y.contiguous(), edges15)
            b2 = torch.bucketize((y / u).contiguous(), edges25_t4)
            ce1 = (torch.nn.functional.cross_entropy(lg[..., :15].reshape(-1, 15), b1.reshape(-1), reduction='none') * mw_flat).sum() / mw_flat.sum()
            ce2 = (torch.nn.functional.cross_entropy(lg[..., 15:].reshape(-1, 25), b2.reshape(-1), reduction='none') * mw_flat).sum() / mw_flat.sum()
            ce = 0.5 * ce1 + 0.5 * ce2
        elif nb == 25:
            pr = lg.softmax(-1); p = (pr * m1_).sum(-1) / ((pr * m0_).sum(-1) + 1e-4)
            b = torch.bucketize((y / u).contiguous(), edges25_t1)
            ce = (torch.nn.functional.cross_entropy(lg.reshape(-1, 25), b.reshape(-1), reduction='none') * mw_flat).sum() / mw_flat.sum()
        else:
            pr = lg.softmax(-1); p = (pr * m1_).sum(-1) / ((pr * m0_).sum(-1) + 1e-4)
            b = torch.bucketize(y.contiguous(), edges15)
            ce = (torch.nn.functional.cross_entropy(lg.reshape(-1, 15), b.reshape(-1), reduction='none') * mw_flat).sum() / mw_flat.sum()
        pf = p.reshape(-1, 2); yf = y.reshape(-1, 2); tf = tch.clamp(-CLIP, CLIP).reshape(-1, 2)
        loss = wcorr_loss(pf, yf, w_y) + 0.1 * (w_y * (pf - yf) ** 2).sum() / (w_y.sum() + 1e-8) + ce + 30.0 * (swk * (pf - tf) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()

    ck_out = torch.load(in_path, map_location='cpu', weights_only=False)
    w_orig = ck_out['sd']['head.weight'].float()[:2 * nb]
    b_orig = ck_out['sd']['head.bias'].float()[:2 * nb]
    w_sh = res_sh.weight.detach().cpu().float()
    w_rg = res_reg.detach().cpu().float()
    b_rg = bias_reg.detach().cpu().float()

    if orig_hskip == 2:
        w_base_sk2 = w_orig.clone()
        w_base_sk2[:, d:] += w_sh
    else:
        w_base_sk2 = torch.cat([w_orig, w_sh], dim=1)

    head_w_r = w_base_sk2[None].repeat(4, 1, 1)
    head_w_r[:, :, d:] += w_rg
    head_b_r = b_orig[None].repeat(4, 1) + b_rg

    ck_out['sd']['head.weight'] = w_base_sk2
    ck_out['sd']['head.bias'] = b_orig
    ck_out['head_w_r'] = head_w_r
    ck_out['head_b_r'] = head_b_r
    ck_out['cfg'] = dict(ck_out['cfg'])
    ck_out['cfg']['hskip'] = 2
    torch.save(ck_out, out_path)
    print(f'Saved {out_path}: head.weight={tuple(w_base_sk2.shape)}, head_w_r={tuple(head_w_r.shape)}, hskip=2', flush=True)
    del m, ck
    torch.cuda.empty_cache()


def upgrade_side_b_sk3(in_path, out_path, tt_path='/dev/shm/train_tchLTA.npy', vt_path='/dev/shm/valid_tchLTARTK.npy', seed=42):
    print(f'\n=== Upgrading Side B (SK=3 Ultra-Slow 1024 + Quote-Change Drift): {in_path} -> {out_path} ===', flush=True)
    TT = np.load(tt_path, mmap_mode='r')
    VT = np.load(vt_path, mmap_mode='r')
    ck = torch.load(in_path, map_location='cuda', weights_only=False)
    m = Net(ck['dscale'], **ck['cfg']).cuda(); m.load_state_dict(ck['sd']); m.eval(); m.save_fin = True
    for p in m.parameters():
        p.requires_grad_(False)
    nb = ck['cfg']['dist']
    d = 192
    orig_hskip = int(ck['cfg'].get('hskip', 0) or 0)
    m1r = ck['sd']['m1r'].cuda(); m0r = ck['sd']['m0r'].cuda()
    dfin = 2 * ck['cfg']['hier'] + 16 + (16 if ck['cfg'].get('sx') else 0)
    d_sk3 = 7 * d + dfin

    res = nn.Linear(d_sk3, 2 * nb, bias=False).cuda()
    nn.init.zeros_(res.weight)
    lr_b = 1.5e-4 if orig_hskip == 2 else 3e-4
    opt = torch.optim.AdamW(res.parameters(), lr=lr_b, weight_decay=3e-1)
    rng = np.random.RandomState(seed)

    t_cand = np.where(TR == 3)[0]
    v_cand = np.where(VR == 3)[0]
    if orig_hskip == 2:
        # Already trained end-to-end with hskip=2: warm up the 4 extra SK=3 blocks lightly on 400 Train + Valid, then finish on Valid x2
        t_sel = rng.choice(t_cand, size=min(len(t_cand), 400), replace=False)
    else:
        t_sel = rng.choice(t_cand, size=min(len(t_cand), 600), replace=False)
    p1 = [('T', t_sel[i:i+8]) for i in range(0, len(t_sel), 8)] + [('V', v_cand[i:i+8]) for i in range(0, len(v_cand), 8)]
    rng.shuffle(p1)
    v1_shuf = rng.permutation(v_cand)
    v2_shuf = rng.permutation(v_cand)
    batches = p1 + [('V', v1_shuf[i:i+8]) for i in range(0, len(v_cand), 8)] + [('V', v2_shuf[i:i+8]) for i in range(0, len(v_cand), 8)]

    for src, idx in batches:
        X_arr = TX if src == 'T' else VX
        Y_arr = TY if src == 'T' else VY
        R_arr = TR if src == 'T' else VR
        T_arr = TT if src == 'T' else VT
        M_arr = PM if src == 'T' else VM
        x = torch.from_numpy(np.asarray(X_arr[idx])).cuda().float()
        y = torch.from_numpy(np.asarray(Y_arr[idx])).cuda().float().clamp(-CLIP, CLIP)[:, WARM:]
        tch = torch.from_numpy(np.asarray(T_arr[idx])).cuda().float()[:, WARM:]
        mw = torch.from_numpy(np.asarray(M_arr[idx, WARM:], np.float32) + 0.1).cuda()
        r = torch.from_numpy(R_arr[idx]).cuda()
        u = torch.from_numpy(UNITS[R_arr[idx]]).cuda()[:, None, None]
        m.tick_r = r
        st = None; o_l = []; fin_l = []; lg_l = []
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            for t in range(0, L, 2500):
                out_c, st = m(x[:, t:t+2500], st)
                o_l.append(m.last_o.float()); fin_l.append(m.last_fin.float()); lg_l.append(out_c[..., 2:].float())
            o_full = torch.cat(o_l, 1); fin_full = torch.cat(fin_l, 1)
            ms = compute_sk3_feats(o_full, fin_full, x)[:, WARM:]
            lg_base = torch.cat(lg_l, 1)[:, WARM:]
        lg = (lg_base + res(ms)).view(len(idx), -1, 2, nb)
        m1_ = m1r[r][:, None]; m0_ = m0r[r][:, None]
        w_y = (y.abs() * mw[..., None]).reshape(-1, 2)
        swk = (mw[..., None] * 2.0).reshape(-1, 1)
        mw_flat = mw[..., None].expand(-1, -1, 2).reshape(-1)
        if nb == 40:
            pr1 = lg[..., :15].softmax(-1); pr2 = lg[..., 15:].softmax(-1)
            p = (pr1 * m1_[..., :15]).sum(-1) / ((pr1 * m0_[..., :15]).sum(-1) + 1e-4) + (pr2 * m1_[..., 15:]).sum(-1) / ((pr2 * m0_[..., 15:]).sum(-1) + 1e-4)
            b1 = torch.bucketize(y.contiguous(), edges15)
            b2 = torch.bucketize((y / u).contiguous(), edges25_t4)
            ce1 = (torch.nn.functional.cross_entropy(lg[..., :15].reshape(-1, 15), b1.reshape(-1), reduction='none') * mw_flat).sum() / mw_flat.sum()
            ce2 = (torch.nn.functional.cross_entropy(lg[..., 15:].reshape(-1, 25), b2.reshape(-1), reduction='none') * mw_flat).sum() / mw_flat.sum()
            ce = 0.5 * ce1 + 0.5 * ce2
        elif nb == 25:
            pr = lg.softmax(-1); p = (pr * m1_).sum(-1) / ((pr * m0_).sum(-1) + 1e-4)
            b = torch.bucketize((y / u).contiguous(), edges25_t1)
            ce = (torch.nn.functional.cross_entropy(lg.reshape(-1, 25), b.reshape(-1), reduction='none') * mw_flat).sum() / mw_flat.sum()
        else:
            pr = lg.softmax(-1); p = (pr * m1_).sum(-1) / ((pr * m0_).sum(-1) + 1e-4)
            b = torch.bucketize(y.contiguous(), edges15)
            ce = (torch.nn.functional.cross_entropy(lg.reshape(-1, 15), b.reshape(-1), reduction='none') * mw_flat).sum() / mw_flat.sum()
        pf = p.reshape(-1, 2); yf = y.reshape(-1, 2); tf = tch.clamp(-CLIP, CLIP).reshape(-1, 2)
        loss = wcorr_loss(pf, yf, w_y) + 0.1 * (w_y * (pf - yf) ** 2).sum() / (w_y.sum() + 1e-8) + ce + 30.0 * (swk * (pf - tf) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()

    ck_out = torch.load(in_path, map_location='cpu', weights_only=False)
    w_orig = ck_out['sd']['head.weight'].float()[:2 * nb]
    w_res = res.weight.detach().cpu().float()
    if orig_hskip == 2:
        # w_orig has [z (d), s8 (d), s64 (d), s256 (d), rin (dfin)]
        # w_res has [s8, s64, s256 (3d), d1, s4, s1024, zqc (4d), rin (dfin)]
        w_new = torch.zeros(2 * nb, 8 * d + dfin, dtype=torch.float32)
        w_new[:, :d] = w_orig[:, :d]
        w_new[:, d:4 * d] = w_orig[:, d:4 * d] + w_res[:, :3 * d]
        w_new[:, 4 * d:8 * d] = w_res[:, 3 * d:7 * d]
        w_new[:, 8 * d:] = w_orig[:, 4 * d:] + w_res[:, 7 * d:]
    else:
        w_new = torch.cat([w_orig, w_res], dim=1)

    ck_out['sd']['head.weight'] = w_new
    ck_out['cfg'] = dict(ck_out['cfg'])
    ck_out['cfg']['hskip'] = 3
    torch.save(ck_out, out_path)
    print(f'Saved {out_path}: head.weight={tuple(w_new.shape)}, hskip=3', flush=True)
    del m, ck
    torch.cuda.empty_cache()
