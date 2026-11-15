"""Upgrade full-data production checkpoints with Multi-Scale Past Hidden-State Memory + Hierarchical Input Skip (MS-HSKIP, hskip=2).
Folds the learned residual head weights [W_orig, W_res] into head.weight of shape (2*nb, 4*192 + dfin) and sets cfg['hskip'] = 2."""
import os, sys
os.environ['CX_FASTSCAN'] = '1'
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, '/workspace/cx')
import linscan
from common import *
from common import _ridx
from make_csub6_tkspr import get_m1rs_15

TX, TY = load('train'); TR = _ridx(len(TX))
VX, VY = load('valid'); VM = np.load(D + 'valid_m.npy', mmap_mode='r'); VR = _ridx(len(VX))
sp = splits(); v1 = sp['v1']; v2 = sp['v2']

TT_A = np.load('/dev/shm/train_tchE8A.npy', mmap_mode='r')
VT_A = np.load('/dev/shm/valid_tchE8ARTK.npy', mmap_mode='r')
TT_B = np.load('/dev/shm/train_tchLTA.npy', mmap_mode='r')
VT_B = np.load('/dev/shm/valid_tchLTARTK.npy', mmap_mode='r')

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


def compute_ms_feats(o, fin):
    h0 = o[:, 0].contiguous()
    s8 = linscan.linrec(torch.full_like(o, 1.0 - 0.125), (0.125 * o).contiguous(), h0)
    s64 = linscan.linrec(torch.full_like(o, 1.0 - 0.015625), (0.015625 * o).contiguous(), h0)
    s256 = linscan.linrec(torch.full_like(o, 1.0 - 0.00390625), (0.00390625 * o).contiguous(), h0)
    return torch.cat([o - s8, s64 - o, s256 - o, fin], -1)


def upgrade_ckpt(in_path, out_path, is_b=False, seed=42):
    print(f'\n=== Upgrading {in_path} -> {out_path} (is_b={is_b}) ===', flush=True)
    ck = torch.load(in_path, map_location='cuda', weights_only=False)
    m = Net(ck['dscale'], **ck['cfg']).cuda(); m.load_state_dict(ck['sd']); m.eval(); m.save_fin = True
    for p in m.parameters():
        p.requires_grad_(False)
    nb = ck['cfg']['dist']
    m1r = ck['sd']['m1r'].cuda(); m0r = ck['sd']['m0r'].cuda()
    m1r_np = m1r.cpu().numpy(); m0r_np = m0r.cpu().numpy()
    dfin = 2 * ck['cfg']['hier'] + 16 + (16 if ck['cfg'].get('sx') else 0)
    d_ms = 3 * 192 + dfin
    res = nn.Linear(d_ms, 2 * nb, bias=False).cuda()
    nn.init.zeros_(res.weight)
    opt = torch.optim.AdamW(res.parameters(), lr=4e-4, weight_decay=2e-1)
    rng = np.random.RandomState(seed)

    if is_b:
        t_cand = np.where(TR == 3)[0]
        v_cand = np.where(VR == 3)[0]
        t_sel = rng.choice(t_cand, size=min(len(t_cand), 800), replace=False)
        batches = [('T', t_sel[i:i+16]) for i in range(0, len(t_sel), 16)] + \
                  [('V', v_cand[i:i+16]) for i in range(0, len(v_cand), 16)] * 2
    else:
        t_sel = rng.choice(len(TX), size=1600, replace=False)
        v_sel = np.arange(len(VX))
        batches = [('T', t_sel[i:i+16]) for i in range(0, len(t_sel), 16)] + \
                  [('V', v_sel[i:i+16]) for i in range(0, len(v_sel), 16)]

    rng.shuffle(batches)
    TT = TT_B if is_b else TT_A
    VT = VT_B if is_b else VT_A

    for src, idx in batches:
        X_arr = TX if src == 'T' else VX
        Y_arr = TY if src == 'T' else VY
        R_arr = TR if src == 'T' else VR
        T_arr = TT if src == 'T' else VT
        x = torch.from_numpy(np.asarray(X_arr[idx])).cuda().float()
        y = torch.from_numpy(np.asarray(Y_arr[idx])).cuda().float().clamp(-CLIP, CLIP)[:, WARM:]
        tch = torch.from_numpy(np.asarray(T_arr[idx])).cuda().float()[:, WARM:]
        r = torch.from_numpy(R_arr[idx]).cuda()
        u = torch.from_numpy(UNITS[R_arr[idx]]).cuda()[:, None, None]
        m.tick_r = r
        st = None; o_l = []; fin_l = []; lg_l = []
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            for t in range(0, L, 2500):
                out_c, st = m(x[:, t:t+2500], st)
                o_l.append(m.last_o.float()); fin_l.append(m.last_fin.float()); lg_l.append(out_c[..., 2:].float())
            o_full = torch.cat(o_l, 1); fin_full = torch.cat(fin_l, 1)
            ms = compute_ms_feats(o_full, fin_full)[:, WARM:]
            lg_base = torch.cat(lg_l, 1)[:, WARM:]
        lg = (lg_base + res(ms)).view(len(idx), -1, 2, nb)
        m1_ = m1r[r][:, None]; m0_ = m0r[r][:, None]
        w = y.abs().reshape(-1, 2)
        if nb == 40:
            pr1 = lg[..., :15].softmax(-1); pr2 = lg[..., 15:].softmax(-1)
            p = (pr1 * m1_[..., :15]).sum(-1) / ((pr1 * m0_[..., :15]).sum(-1) + 1e-4) + (pr2 * m1_[..., 15:]).sum(-1) / ((pr2 * m0_[..., 15:]) .sum(-1) + 1e-4)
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
        loss = wcorr_loss(p.reshape(-1, 2), y.reshape(-1, 2), w) + 15.0 * wcorr_loss(p.reshape(-1, 2), tch.reshape(-1, 2), w) + ce
        opt.zero_grad(); loss.backward(); opt.step()

    res.eval()
    # Fold [W_orig, W_res] into head.weight and save upgraded checkpoint
    ck_out = torch.load(in_path, map_location='cpu', weights_only=False)
    w_orig = ck_out['sd']['head.weight'].float()
    w_res = res.weight.detach().cpu().float()
    ck_out['sd']['head.weight'] = torch.cat([w_orig, w_res], dim=1)
    ck_out['cfg'] = dict(ck_out['cfg'])
    ck_out['cfg']['hskip'] = 2
    torch.save(ck_out, out_path)
    print(f'Saved {out_path} with head.weight={tuple(ck_out["sd"]["head.weight"].shape)} and hskip={ck_out["cfg"]["hskip"]}', flush=True)


if __name__ == '__main__':
    models = [
        ('runs/PARF2TK15E_s96_last.pt', 'runs/PARF2TK15E_MS_s96_last.pt', False, 96),
        ('runs/PARF2TK25_s197_last.pt', 'runs/PARF2TK25_MS_s197_last.pt', False, 197),
        ('runs/PARF2TK40E_s197_last.pt', 'runs/PARF2TK40E_MS_s197_last.pt', False, 197),
        ('runs/PARF2TK40E_s300_last.pt', 'runs/PARF2TK40E_MS_s300_last.pt', False, 300),
        ('runs/QBRF2TK40E_s96_last.pt', 'runs/QBRF2TK40E_MS_s96_last.pt', True, 96),
        ('runs/QBRF2TK25_s197_last.pt', 'runs/QBRF2TK25_MS_s197_last.pt', True, 197),
        ('runs/LX_s96FTK15E_last.pt', 'runs/LX_s96FTK15E_MS_last.pt', True, 96),
    ]
    for inp, outp, is_b, s in models:
        upgrade_ckpt('/workspace/cx/' + inp, '/workspace/cx/' + outp, is_b=is_b, seed=s)
