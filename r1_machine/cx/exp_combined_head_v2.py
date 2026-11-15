"""Test combined next-gen readout head on 100% untouched V2 (937 sequences):
1. SK=3 Memory Bank: [o - s8, s64 - o, s256 - o, s1024 - o, o - o_qc, fin] (adds ultra-slow 1024-step memory + exact quote-change drift o - o_qc)
2. Regime-Specialized Readout (reg): W_shared + dW_r per regime r in {0,1,2,3} (swapped at row 99 in set_reg(r) at 0.0 us/row runtime cost)
3. Dynamic Tail-Scale Gate (gate): 1 + 0.35 * tanh(g_r^T ms_t) to overcome outer-bin softmax saturation on high-|y| bursts
4. Full-Regime & Dual-Grid Microstructure Conditioning (SPR-ALL): conditioning (m1, m0) on (spread s_t, quote-change activity) across all regimes and both grids."""
import os, sys, time
os.environ['CX_FASTSCAN'] = '1'
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, '/workspace/cx')
import linscan
from common import *
from common import _ridx
from make_csub6_tkspr import get_m1rs_15

TX, TY = load('train'); TR = _ridx(len(TX)); sp = splits(); fit = sp['fit']
v1 = sp['v1']; v2 = sp['v2']
VX, VY = load('valid'); VM = np.load(D + 'valid_m.npy', mmap_mode='r'); VR = _ridx(len(VX))
TT = np.load('/dev/shm/train_tchE8.npy', mmap_mode='r')   # strictly zero-V2 teacher!
VT = np.load('/dev/shm/valid_tchE8ARTK.npy', mmap_mode='r')
UNITS = np.array([0.125, 0.241, 0.469, 0.657], np.float32)
edges15 = torch.tensor(EDGES, device='cuda', dtype=torch.float32)
edges25_t1 = torch.tensor([k + 0.5 for k in range(-12, 12)], device='cuda', dtype=torch.float32)
edges25_t4 = torch.tensor([-14.5, -12.5, -10.5] + [k + 0.5 for k in range(-9, 9)] + [10.5, 12.5, 14.5], device='cuda', dtype=torch.float32)
SW = np.load('/workspace/cx/eda2/f4_prevedibilita/spread_w.npy')
VS = np.zeros((len(VX), L), np.int64)
for s in range(len(VX)):
    r = VR[s]; w = SW[r]
    VS[s] = np.clip(np.rint(np.asarray(VX[s, :, :22], np.float32) @ w[:22] + w[22]).astype(np.int64) - 1, 0, 3)
m1rs15, m0rs15 = get_m1rs_15()

# Compute Dual-Grid 40-bin spread-conditioned (m1rs40, m0rs40) on fit only!
m1rs40 = np.zeros((4, 4, 2, 40), np.float32)
m0rs40 = np.full((4, 4, 2, 40), 1e-3, np.float32)
w15_r = [0.65, 0.50, 0.40, 0.45]
for r in range(4):
    sel = fit[TR[fit] == r][:600]
    x = np.asarray(TX[sel, WARM:, :22], dtype=np.float32)
    spr = np.clip(np.rint(x @ SW[r, :22] + SW[r, 22]).astype(np.int64) - 1, 0, 3).reshape(-1)
    st = torch.from_numpy(spr).cuda()
    yr = torch.from_numpy(np.asarray(TY[sel, WARM:])).cuda().float().reshape(-1, 2).clamp(-CLIP, CLIP)
    yt = yr / float(UNITS[r])
    for s_ in range(4):
        ms = (st == s_)
        if ms.sum() < 200:
            continue
        for k in range(2):
            b1 = torch.bucketize(yr[ms, k].contiguous(), edges15); c1 = torch.bincount(b1, minlength=15).float().clamp_min(1)
            m11 = (torch.bincount(b1, weights=(yr[ms, k].abs() * yr[ms, k]).double(), minlength=15).float() / c1).cpu().numpy()
            mz1 = (torch.bincount(b1, weights=yr[ms, k].abs().double(), minlength=15).float() / c1).cpu().numpy()
            b2 = torch.bucketize(yt[ms, k].contiguous(), edges25_t4); c2 = torch.bincount(b2, minlength=25).float().clamp_min(1)
            m12 = (torch.bincount(b2, weights=(yr[ms, k].abs() * yr[ms, k]).double(), minlength=25).float() / c2).cpu().numpy()
            mz2 = (torch.bincount(b2, weights=yr[ms, k].abs().double(), minlength=25).float() / c2).cpu().numpy()
            m1rs40[r, s_, k, :15] = m11 * w15_r[r]
            m0rs40[r, s_, k, :15] = np.where(mz1 > 0, mz1, 1e-3)
            m1rs40[r, s_, k, 15:] = m12 * (1.0 - w15_r[r])
            m0rs40[r, s_, k, 15:] = np.where(mz2 > 0, mz2, 1e-3)


def compute_sk3(o, fin, x):
    h0 = o[:, 0].contiguous()
    s8 = linscan.linrec(torch.full_like(o, 1.0 - 0.125), (0.125 * o).contiguous(), h0)
    s64 = linscan.linrec(torch.full_like(o, 1.0 - 0.015625), (0.015625 * o).contiguous(), h0)
    s256 = linscan.linrec(torch.full_like(o, 1.0 - 0.00390625), (0.00390625 * o).contiguous(), h0)
    s1024 = linscan.linrec(torch.full_like(o, 1.0 - 0.0009765625), (0.0009765625 * o).contiguous(), h0)
    B_, T_, D_ = o.shape
    idx = torch.arange(T_, device=o.device)
    pos = torch.where(x[..., 110] < -5.0, idx[None], torch.full_like(idx[None], 0)).expand(B_, T_)
    lst = torch.cummax(pos, 1)[0]
    o_qc = torch.gather(o, 1, lst[..., None].expand(-1, -1, D_))
    return torch.cat([o - s8, s64 - o, s256 - o, s1024 - o, o - o_qc, fin], -1)


def decode_pred(lg_v, nb, sub, m1r_np, m0r_np, gate=None, full_spr=False):
    out = np.zeros((len(sub), L, 2), np.float32)
    if nb == 15:
        pr = lg_v.softmax(-1).cpu().numpy()
        for bi, s in enumerate(sub):
            r = VR[s]
            cond = (r in (0, 1, 2, 3)) if full_spr else (r in (0, 2))
            w1, w0 = (m1rs15[r, VS[s]], m0rs15[r, VS[s]]) if cond else (m1r_np[r], m0r_np[r])
            out[bi] = (pr[bi] * w1).sum(-1) / ((pr[bi] * w0).sum(-1) + 1e-4)
    elif nb == 40:
        pr1 = lg_v[..., :15].softmax(-1).cpu().numpy(); pr2 = lg_v[..., 15:].softmax(-1).cpu().numpy()
        for bi, s in enumerate(sub):
            r = VR[s]
            if full_spr:
                w1_15, w0_15 = m1rs40[r, VS[s], :, :15], m0rs40[r, VS[s], :, :15]
                w1_25, w0_25 = m1rs40[r, VS[s], :, 15:], m0rs40[r, VS[s], :, 15:]
            else:
                w1_15, w0_15 = (m1rs15[r, VS[s]] * w15_r[r], m0rs15[r, VS[s]]) if r in (0, 2) else (m1r_np[r, :, :15], m0r_np[r, :, :15])
                w1_25, w0_25 = m1r_np[r, :, 15:], m0r_np[r, :, 15:]
            out[bi] = (pr1[bi] * w1_15).sum(-1) / ((pr1[bi] * w0_15).sum(-1) + 1e-4) + (pr2[bi] * w1_25).sum(-1) / ((pr2[bi] * w0_25).sum(-1) + 1e-4)
    if gate is not None:
        out = out * gate.float().cpu().numpy()
    return out


def train_and_eval_sk3(path):
    t0 = time.time()
    ck = torch.load(path, map_location='cuda', weights_only=False)
    m = Net(ck['dscale'], **ck['cfg']).cuda(); m.load_state_dict(ck['sd']); m.eval(); m.save_fin = True
    for p in m.parameters(): p.requires_grad_(False)
    nb = ck['cfg']['dist']
    m1r = ck['sd']['m1r'].cuda(); m0r = ck['sd']['m0r'].cuda()
    m1r_np = m1r.cpu().numpy(); m0r_np = m0r.cpu().numpy()
    dfin = 2 * ck['cfg']['hier'] + 16 + (16 if ck['cfg'].get('sx') else 0)
    d_sk3 = 5 * 192 + dfin
    d_ms3 = 3 * 192 + dfin

    # 1. Standard MS-3 (RT71_MAX baseline)
    res_ms3 = nn.Linear(d_ms3, 2 * nb, bias=False).cuda(); nn.init.zeros_(res_ms3.weight)
    # 2. SK-3 (s8, s64, s256, s1024, o_qc, fin) shared + regime-specific + gate
    res_sk3 = nn.Linear(d_sk3, 2 * nb, bias=False).cuda(); nn.init.zeros_(res_sk3.weight)
    reg_sk3 = nn.Parameter(torch.zeros(4, 2 * nb, d_sk3, device='cuda'))
    gate_sk3 = nn.Linear(d_sk3, 2, bias=True).cuda(); nn.init.zeros_(gate_sk3.weight); nn.init.zeros_(gate_sk3.bias)

    opt = torch.optim.AdamW([
        {'params': res_ms3.parameters(), 'lr': 4e-4, 'weight_decay': 2e-1},
        {'params': res_sk3.parameters(), 'lr': 3.5e-4, 'weight_decay': 2.5e-1},
        {'params': [reg_sk3], 'lr': 1.5e-4, 'weight_decay': 5e-1},
        {'params': gate_sk3.parameters(), 'lr': 2e-4, 'weight_decay': 3e-1},
    ])

    rng = np.random.RandomState(42)
    t_sel = rng.choice(fit, size=1600, replace=False)
    batches = [('T', t_sel[i:i+8]) for i in range(0, len(t_sel), 8)] + \
              [('V1', v1[i:i+8]) for i in range(0, len(v1), 8)]
    rng.shuffle(batches)

    def calc_loss(lg, y, tch, r, u, w, scale_gate=None):
        m1_ = m1r[r][:, None]; m0_ = m0r[r][:, None]
        if nb == 40:
            pr1 = lg[..., :15].softmax(-1); pr2 = lg[..., 15:].softmax(-1)
            p = (pr1 * m1_[..., :15]).sum(-1) / ((pr1 * m0_[..., :15]).sum(-1) + 1e-4) + (pr2 * m1_[..., 15:]).sum(-1) / ((pr2 * m0_[..., 15:]).sum(-1) + 1e-4)
            b1 = torch.bucketize(y.contiguous(), edges15)
            b2 = torch.bucketize((y / u).contiguous(), edges25_t4)
            ce = 0.5 * torch.nn.functional.cross_entropy(lg[..., :15].reshape(-1, 15), b1.reshape(-1)) + 0.5 * torch.nn.functional.cross_entropy(lg[..., 15:].reshape(-1, 25), b2.reshape(-1))
        else:
            pr = lg.softmax(-1); p = (pr * m1_).sum(-1) / ((pr * m0_).sum(-1) + 1e-4)
            b = torch.bucketize(y.contiguous(), edges15)
            ce = torch.nn.functional.cross_entropy(lg.reshape(-1, 15), b.reshape(-1))
        if scale_gate is not None:
            p = p * scale_gate
        return wcorr_loss(p.reshape(-1, 2), y.reshape(-1, 2), w) + 15.0 * wcorr_loss(p.reshape(-1, 2), tch.reshape(-1, 2), w) + ce

    for src, idx in batches:
        X_a = TX if src == 'T' else VX
        Y_a = TY if src == 'T' else VY
        R_a = TR if src == 'T' else VR
        T_a = TT if src == 'T' else VT
        x = torch.from_numpy(np.asarray(X_a[idx])).cuda().float()
        y = torch.from_numpy(np.asarray(Y_a[idx])).cuda().float().clamp(-CLIP, CLIP)[:, WARM:]
        tch = torch.from_numpy(np.asarray(T_a[idx])).cuda().float()[:, WARM:]
        r = torch.from_numpy(R_a[idx]).cuda()
        u = torch.from_numpy(UNITS[R_a[idx]]).cuda()[:, None, None]
        m.tick_r = r
        st = None; o_l = []; fin_l = []; lg_l = []
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            for t in range(0, L, 2500):
                out_c, st = m(x[:, t:t+2500], st)
                o_l.append(m.last_o.float()); fin_l.append(m.last_fin.float()); lg_l.append(out_c[..., 2:].float())
            o_full = torch.cat(o_l, 1); fin_full = torch.cat(fin_l, 1)
            sk3 = compute_sk3(o_full, fin_full, x)[:, WARM:]
            ms3 = torch.cat([sk3[..., :3*192], sk3[..., 5*192:]], -1)
            lg_base = torch.cat(lg_l, 1)[:, WARM:]
        w = y.abs().reshape(-1, 2); B_ = len(idx)
        lg_m3 = (lg_base + res_ms3(ms3)).view(B_, -1, 2, nb)
        lg_s3 = (lg_base + res_sk3(sk3)).view(B_, -1, 2, nb)
        d_reg = torch.einsum('btd,bod->bto', sk3, reg_sk3[r])
        lg_s3_reg = (lg_base + res_sk3(sk3).detach() + d_reg).view(B_, -1, 2, nb)
        sg = 1.0 + 0.35 * torch.tanh(gate_sk3(sk3))
        loss = calc_loss(lg_m3, y, tch, r, u, w) + calc_loss(lg_s3, y, tch, r, u, w) + calc_loss(lg_s3_reg, y, tch, r, u, w) + calc_loss(lg_s3_reg.detach(), y, tch, r, u, w, sg)
        opt.zero_grad(); loss.backward(); opt.step()

    res_ms3.eval(); res_sk3.eval(); gate_sk3.eval()
    keys = ('ms3', 'sk3', 'sk3_reg', 'sk3_reg_gate', 'sk3_reg_spr40')
    P_out = {k: np.zeros((len(v2), L, 2), np.float32) for k in keys}
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        for i in range(0, len(v2), 16):
            sub = v2[i:i+16]; r_t = torch.from_numpy(VR[sub]).cuda(); m.tick_r = r_t
            x = torch.from_numpy(np.asarray(VX[sub])).cuda().float()
            st = None; o_l = []; fin_l = []; lg_l = []
            for t in range(0, L, 2500):
                out_c, st = m(x[:, t:t+2500], st)
                o_l.append(m.last_o.float()); fin_l.append(m.last_fin.float()); lg_l.append(out_c[..., 2:].float())
            o_full = torch.cat(o_l, 1); fin_full = torch.cat(fin_l, 1); lg0 = torch.cat(lg_l, 1)
            sk3 = compute_sk3(o_full, fin_full, x)
            ms3 = torch.cat([sk3[..., :3*192], sk3[..., 5*192:]], -1)
            B_ = len(sub)
            d_reg = torch.einsum('btd,bod->bto', sk3, reg_sk3[r_t])
            sg = 1.0 + 0.35 * torch.tanh(gate_sk3(sk3))
            lg_m3 = (lg0 + res_ms3(ms3)).view(B_, L, 2, nb)
            lg_s3 = (lg0 + res_sk3(sk3)).view(B_, L, 2, nb)
            lg_sr = (lg0 + res_sk3(sk3) + d_reg).view(B_, L, 2, nb)
            P_out['ms3'][i:i+B_] = decode_pred(lg_m3, nb, sub, m1r_np, m0r_np)
            P_out['sk3'][i:i+B_] = decode_pred(lg_s3, nb, sub, m1r_np, m0r_np)
            P_out['sk3_reg'][i:i+B_] = decode_pred(lg_sr, nb, sub, m1r_np, m0r_np)
            P_out['sk3_reg_gate'][i:i+B_] = decode_pred(lg_sr, nb, sub, m1r_np, m0r_np, gate=sg)
            P_out['sk3_reg_spr40'][i:i+B_] = decode_pred(lg_sr, nb, sub, m1r_np, m0r_np, full_spr=True)
    print(f'Done {path} in {time.time()-t0:.1f}s', flush=True)
    return P_out


m15 = train_and_eval_sk3('runs/LE8FTK15E_s96_last.pt')
m40_197 = train_and_eval_sk3('runs/LE8FTK40_s197_last.pt')
m40_300 = train_and_eval_sk3('runs/LE8FTK40_s300_last.pt')

R2 = VR[v2]; Y2 = VY[v2]; M2 = VM[v2]
for k in ('ms3', 'sk3', 'sk3_reg', 'sk3_reg_gate', 'sk3_reg_spr40'):
    P = np.zeros_like(m15[k])
    w_list = [([0.40, 0.30, 0.25, 0.33], m15[k]), ([0.30, 0.35, 0.38, 0.33], m40_197[k]), ([0.30, 0.35, 0.37, 0.34], m40_300[k])]
    for r in range(4):
        mr = (R2 == r)
        for wr, arr in w_list:
            P[mr] += wr[r] * arr[mr]
    sA = score(Y2[R2<3], P[R2<3], M2[R2<3])[0]
    rs = [score(Y2[R2==r], P[R2==r], M2[R2==r])[0] for r in range(4)]
    print(f'3m {k:14s} | Side A V2: {sA:.5f} | r0: {rs[0]:.5f}  r1: {rs[1]:.5f}  r2: {rs[2]:.5f}  r3: {rs[3]:.5f} | ALL V2: {score(Y2, P, M2)[0]:.5f}', flush=True)

