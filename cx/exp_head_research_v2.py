"""Intensive Out-of-Sample V2 Research on Advanced Readout Heads & Memory Architectures:
1. Base Dual-Grid + SPR (RT70a / 3m Base)
2. Shared MS-HSKIP (3 scales: 8, 64, 256 + fin) [RT71_MAX]
3. Extended MS-HSKIP-6 + Quote-Change Drift (scales 1, 4, 16, 64, 256, 1024 + (o_t - o_last_qc) + fin)
4. Regime-Specialized MS-HSKIP (W_shared + dW_r per regime r in {0,1,2,3}, swapped at set_reg(r) at 0.0 us/row cost)
5. Dynamic Tail-Scale Gate (breaks softmax outer-bin saturation during high-|y| bursts)
All trained strictly on Train + V1 (zero V2) and evaluated on 100% untouched V2 (937 sequences)."""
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
TT = np.load('/dev/shm/train_tchE8A.npy', mmap_mode='r')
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
m1rs, m0rs = get_m1rs_15()


def compute_ms3(o, fin):
    h0 = o[:, 0].contiguous()
    s8 = linscan.linrec(torch.full_like(o, 1.0 - 0.125), (0.125 * o).contiguous(), h0)
    s64 = linscan.linrec(torch.full_like(o, 1.0 - 0.015625), (0.015625 * o).contiguous(), h0)
    s256 = linscan.linrec(torch.full_like(o, 1.0 - 0.00390625), (0.00390625 * o).contiguous(), h0)
    return torch.cat([o - s8, s64 - o, s256 - o, fin], -1)


def compute_ms6_qc(o, fin, x):
    h0 = o[:, 0].contiguous()
    d1 = o - torch.cat([o[:, :1], o[:, :-1]], 1)
    s4 = linscan.linrec(torch.full_like(o, 1.0 - 0.25), (0.25 * o).contiguous(), h0)
    s16 = linscan.linrec(torch.full_like(o, 1.0 - 0.0625), (0.0625 * o).contiguous(), h0)
    s64 = linscan.linrec(torch.full_like(o, 1.0 - 0.015625), (0.015625 * o).contiguous(), h0)
    s256 = linscan.linrec(torch.full_like(o, 1.0 - 0.00390625), (0.00390625 * o).contiguous(), h0)
    s1024 = linscan.linrec(torch.full_like(o, 1.0 - 0.0009765625), (0.0009765625 * o).contiguous(), h0)
    # Quote-change drift: o_t - o at last i0 quote change (x[..., 110] < -5)
    B_, T_, D_ = o.shape
    idx = torch.arange(T_, device=o.device)
    pos = torch.where(x[..., 110] < -5.0, idx[None], torch.full_like(idx[None], 0)).expand(B_, T_)
    lst = torch.cummax(pos, 1)[0]
    o_qc = torch.gather(o, 1, lst[..., None].expand(-1, -1, D_))
    return torch.cat([d1, o - s4, o - s16, s64 - o, s256 - o, s1024 - o, o - o_qc, fin], -1)


def decode_pred(lg_v, nb, sub, m1r_np, m0r_np, gate=None):
    out = np.zeros((len(sub), L, 2), np.float32)
    if nb == 15:
        pr = lg_v.softmax(-1).cpu().numpy()
        for bi, s in enumerate(sub):
            r = VR[s]
            w1, w0 = (m1rs[r, VS[s]], m0rs[r, VS[s]]) if r in (0, 2) else (m1r_np[r], m0r_np[r])
            out[bi] = (pr[bi] * w1).sum(-1) / ((pr[bi] * w0).sum(-1) + 1e-4)
    elif nb == 25:
        pr = lg_v.softmax(-1).cpu().numpy()
        for bi, s in enumerate(sub):
            r = VR[s]
            out[bi] = (pr[bi] * m1r_np[r]).sum(-1) / ((pr[bi] * m0r_np[r]).sum(-1) + 1e-4)
    elif nb == 40:
        pr1 = lg_v[..., :15].softmax(-1).cpu().numpy(); pr2 = lg_v[..., 15:].softmax(-1).cpu().numpy()
        w15 = [0.65, 0.50, 0.40, 0.45]
        for bi, s in enumerate(sub):
            r = VR[s]
            w1, w0 = (m1rs[r, VS[s]] * w15[r], m0rs[r, VS[s]]) if r in (0, 2) else (m1r_np[r, :, :15], m0r_np[r, :, :15])
            out[bi] = (pr1[bi] * w1).sum(-1) / ((pr1[bi] * w0).sum(-1) + 1e-4) + (pr2[bi] * m1r_np[r, :, 15:]).sum(-1) / ((pr2[bi] * m0r_np[r, :, 15:]).sum(-1) + 1e-4)
    if gate is not None:
        out = out * gate.float().cpu().numpy()
    return out


def eval_all_variants(path):
    t0 = time.time()
    ck = torch.load(path, map_location='cuda', weights_only=False)
    m = Net(ck['dscale'], **ck['cfg']).cuda(); m.load_state_dict(ck['sd']); m.eval(); m.save_fin = True
    for p in m.parameters(): p.requires_grad_(False)
    nb = ck['cfg']['dist']
    m1r = ck['sd']['m1r'].cuda(); m0r = ck['sd']['m0r'].cuda()
    m1r_np = m1r.cpu().numpy(); m0r_np = m0r.cpu().numpy()
    dfin = 2 * ck['cfg']['hier'] + 16 + (16 if ck['cfg'].get('sx') else 0)
    d3 = 3 * 192 + dfin
    d7 = 7 * 192 + dfin

    # Variant 1: Shared MS-3 (current RT71_MAX)
    res3 = nn.Linear(d3, 2 * nb, bias=False).cuda(); nn.init.zeros_(res3.weight)
    # Variant 2: Extended MS-6 + QC-Drift
    res7 = nn.Linear(d7, 2 * nb, bias=False).cuda(); nn.init.zeros_(res7.weight)
    # Variant 3: Regime-Specific MS-3 (shared base + per-regime delta)
    res3_reg = nn.Parameter(torch.zeros(4, 2 * nb, d3, device='cuda'))
    # Variant 4: MS-3 + Dynamic Tail-Scale Gate
    res3_g = nn.Linear(d3, 2 * nb, bias=False).cuda(); nn.init.zeros_(res3_g.weight)
    gate_lin = nn.Linear(d3, 2, bias=True).cuda(); nn.init.zeros_(gate_lin.weight); nn.init.zeros_(gate_lin.bias)

    opt = torch.optim.AdamW([
        {'params': res3.parameters(), 'lr': 4e-4, 'weight_decay': 2e-1},
        {'params': res7.parameters(), 'lr': 3e-4, 'weight_decay': 3e-1},
        {'params': [res3_reg], 'lr': 2e-4, 'weight_decay': 5e-1},
        {'params': list(res3_g.parameters()) + list(gate_lin.parameters()), 'lr': 4e-4, 'weight_decay': 2e-1},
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
        elif nb == 25:
            pr = lg.softmax(-1); p = (pr * m1_).sum(-1) / ((pr * m0_).sum(-1) + 1e-4)
            b = torch.bucketize((y / u).contiguous(), edges25_t1)
            ce = torch.nn.functional.cross_entropy(lg.reshape(-1, 25), b.reshape(-1))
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
            ms3 = compute_ms3(o_full, fin_full)[:, WARM:]
            ms7 = compute_ms6_qc(o_full, fin_full, x)[:, WARM:]
            lg_base = torch.cat(lg_l, 1)[:, WARM:]
        w = y.abs().reshape(-1, 2)
        B_ = len(idx)
        lg1 = (lg_base + res3(ms3)).view(B_, -1, 2, nb)
        lg2 = (lg_base + res7(ms7)).view(B_, -1, 2, nb)
        # Regime-specific: shared res3.detach() + res3_reg[r]
        d_reg = torch.einsum('btd,bod->bto', ms3, res3_reg[r])
        lg3 = (lg_base + res3(ms3).detach() + d_reg).view(B_, -1, 2, nb)
        # Dynamic tail-scale gate
        lg4 = (lg_base + res3_g(ms3)).view(B_, -1, 2, nb)
        sg = 1.0 + 0.35 * torch.tanh(gate_lin(ms3))

        loss = calc_loss(lg1, y, tch, r, u, w) + calc_loss(lg2, y, tch, r, u, w) + calc_loss(lg3, y, tch, r, u, w) + calc_loss(lg4, y, tch, r, u, w, sg)
        opt.zero_grad(); loss.backward(); opt.step()

    res3.eval(); res7.eval(); res3_g.eval(); gate_lin.eval()
    P_out = {k: np.zeros((len(v2), L, 2), np.float32) for k in ('base', 'ms3', 'ms7', 'reg_ms3', 'gate_ms3')}
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        for i in range(0, len(v2), 16):
            sub = v2[i:i+16]; r_t = torch.from_numpy(VR[sub]).cuda(); m.tick_r = r_t
            x = torch.from_numpy(np.asarray(VX[sub])).cuda().float()
            st = None; o_l = []; fin_l = []; lg_l = []
            for t in range(0, L, 2500):
                out_c, st = m(x[:, t:t+2500], st)
                o_l.append(m.last_o.float()); fin_l.append(m.last_fin.float()); lg_l.append(out_c[..., 2:].float())
            o_full = torch.cat(o_l, 1); fin_full = torch.cat(fin_l, 1); lg0 = torch.cat(lg_l, 1)
            ms3 = compute_ms3(o_full, fin_full)
            ms7 = compute_ms6_qc(o_full, fin_full, x)
            B_ = len(sub)
            d_reg = torch.einsum('btd,bod->bto', ms3, res3_reg[r_t])
            sg = 1.0 + 0.35 * torch.tanh(gate_lin(ms3))
            P_out['base'][i:i+B_] = decode_pred(lg0.view(B_, L, 2, nb), nb, sub, m1r_np, m0r_np)
            P_out['ms3'][i:i+B_] = decode_pred((lg0 + res3(ms3)).view(B_, L, 2, nb), nb, sub, m1r_np, m0r_np)
            P_out['ms7'][i:i+B_] = decode_pred((lg0 + res7(ms7)).view(B_, L, 2, nb), nb, sub, m1r_np, m0r_np)
            P_out['reg_ms3'][i:i+B_] = decode_pred((lg0 + res3(ms3) + d_reg).view(B_, L, 2, nb), nb, sub, m1r_np, m0r_np)
            P_out['gate_ms3'][i:i+B_] = decode_pred((lg0 + res3_g(ms3)).view(B_, L, 2, nb), nb, sub, m1r_np, m0r_np, sg)
    print(f'Done {path} in {time.time()-t0:.1f}s', flush=True)
    return P_out


# First evaluate the new end-to-end LE8FTK40X_MS_s96_last.pt on V2!
if os.path.exists('runs/LE8FTK40X_MS_s96_last.pt'):
    ckx = torch.load('runs/LE8FTK40X_MS_s96_last.pt', map_location='cuda', weights_only=False)
    mx = Net(ckx['dscale'], **ckx['cfg']).cuda(); mx.load_state_dict(ckx['sd']); mx.eval()
    m1rx = ckx['sd']['m1r'].cpu().numpy(); m0rx = ckx['sd']['m0r'].cpu().numpy()
    px_base = np.zeros((len(v2), L, 2), np.float32); px_spr = np.zeros((len(v2), L, 2), np.float32)
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        for i in range(0, len(v2), 16):
            sub = v2[i:i+16]; mx.tick_r = torch.from_numpy(VR[sub]).cuda()
            x = torch.from_numpy(np.asarray(VX[sub])).cuda().float()
            st = None; lg_l = []; p_l = []
            for t in range(0, L, 2500):
                out_c, st = mx(x[:, t:t+2500], st)
                p_l.append(out_c[..., :2].float()); lg_l.append(out_c[..., 2:].float())
            px_base[i:i+len(sub)] = torch.cat(p_l, 1).cpu().numpy()
            lg_v = torch.cat(lg_l, 1).view(len(sub), L, 2, 40)
            px_spr[i:i+len(sub)] = decode_pred(lg_v, 40, sub, m1rx, m0rx)
    R2 = VR[v2]; Y2 = VY[v2]; M2 = VM[v2]
    for nm, P in [('LE8FTK40X_MS_s96 (raw)', px_base), ('LE8FTK40X_MS_s96 (+SPR)', px_spr)]:
        sA = score(Y2[R2<3], P[R2<3], M2[R2<3])[0]
        rs = [score(Y2[R2==r], P[R2==r], M2[R2==r])[0] for r in range(4)]
        print(f'{nm:26s} | Side A V2: {sA:.5f} | r0: {rs[0]:.5f}  r1: {rs[1]:.5f}  r2: {rs[2]:.5f}  r3: {rs[3]:.5f} | ALL V2: {score(Y2, P, M2)[0]:.5f}', flush=True)

m15 = eval_all_variants('runs/LE8FTK15E_s96_last.pt')
m40_197 = eval_all_variants('runs/LE8FTK40_s197_last.pt')
m40_300 = eval_all_variants('runs/LE8FTK40_s300_last.pt')

R2 = VR[v2]; Y2 = VY[v2]; M2 = VM[v2]
for k in ('base', 'ms3', 'ms7', 'reg_ms3', 'gate_ms3'):
    P = np.zeros_like(m15[k])
    w_list = [([0.40, 0.30, 0.25, 0.33], m15[k]), ([0.30, 0.35, 0.38, 0.33], m40_197[k]), ([0.30, 0.35, 0.37, 0.34], m40_300[k])]
    for r in range(4):
        mr = (R2 == r)
        for wr, arr in w_list:
            P[mr] += wr[r] * arr[mr]
    sA = score(Y2[R2<3], P[R2<3], M2[R2<3])[0]
    rs = [score(Y2[R2==r], P[R2==r], M2[R2==r])[0] for r in range(4)]
    print(f'3m {k:10s} | Side A V2: {sA:.5f} | r0: {rs[0]:.5f}  r1: {rs[1]:.5f}  r2: {rs[2]:.5f}  r3: {rs[3]:.5f} | ALL V2: {score(Y2, P, M2)[0]:.5f}', flush=True)
    if os.path.exists('runs/LE8FTK40X_MS_s96_last.pt'):
        P4 = 0.70 * P + 0.30 * px_spr
        sA4 = score(Y2[R2<3], P4[R2<3], M2[R2<3])[0]
        rs4 = [score(Y2[R2==r], P4[R2==r], M2[R2==r])[0] for r in range(4)]
        print(f'4m (+40X_MS) {k:6s} | Side A V2: {sA4:.5f} | r0: {rs4[0]:.5f}  r1: {rs4[1]:.5f}  r2: {rs4[2]:.5f}  r3: {rs4[3]:.5f} | ALL V2: {score(Y2, P4, M2)[0]:.5f}', flush=True)

