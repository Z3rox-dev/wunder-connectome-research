"""Decompose what the best model (T12H_s96) sees and uses, and look for internal bottlenecks.
(A) permutation importance per input group (whole group swapped with another sequence, same time index)
(B) how far back it looks: gradient of the output w.r.t. inputs at each lag
(C) probes on internal representations (fit on half the sequences, test on the other half):
    encoder output (current row only) / after layer 1 / final state / final state + lagged final states / + raw row
    -> a probe that beats the model's own output = information present inside but not used (head/objective bottleneck);
       lagged states adding = memory bottleneck (the state forgets useful things)."""
import sys, numpy as np, torch, torch.nn as nn
sys.path.insert(0, '/workspace/cx'); from common import *
torch.manual_seed(0); dev = 'cuda'
VX, VY = load('valid'); VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:]).astype(np.float32); sp = splits()
UV = np.load(D + 'valid_unit.npy'); big = lambda ids: np.abs(UV[ids] - 0.657) < 0.03
ck = torch.load('runs/T12H_s96.pt', weights_only=False); model = Net(ck['dscale'], **ck['cfg']).to(dev); model.load_state_dict(ck['sd']); model.eval()
rs = np.random.RandomState(0); A_ids = np.sort(rs.choice(sp['v1'], 120, replace=False)); B_ids = np.sort(rs.choice(sp['v2'], 120, replace=False)); ALL = np.r_[A_ids, B_ids]
def wp(y, p, w):
    o = []
    for t in range(2):
        yy = np.clip(y[:, t], -2, 2); pp = np.clip(p[:, t], -2, 2); ww = np.abs(yy) * w; s = ww.sum(); my, mp = (ww * yy).sum() / s, (ww * pp).sum() / s
        o.append((ww * (yy - my) * (pp - mp)).sum() / np.sqrt((ww * (yy - my) ** 2).sum() * (ww * (pp - mp) ** 2).sum()))
    return float(np.mean(o))
def run(ids, perm=None, cap=False):
    """returns preds (n,L,2); with cap: dict of representations at scored rows"""
    out = np.zeros((len(ids), L, 2), np.float32); reps = {k: [] for k in ('f', 'h1', 'o', 'o50', 'o200', 'o1000', 'x')}; meta = []
    store = {}
    h1 = model.rnn.register_forward_pre_hook(lambda m, a: store.__setitem__('f', a[0]))
    h2 = model.rnn.register_forward_hook(lambda m, a, r: store.__setitem__('o', r[0]))
    h3 = model.rnn.n1[1].register_forward_pre_hook(lambda m, a: store.__setitem__('h1', a[0]))
    for i in range(0, len(ids), 16):
        b = ids[i:i + 16]; x = torch.from_numpy(np.asarray(VX[b])).to(dev).float()
        if perm is not None:
            lo, hi = perm; x[..., lo:hi] = x.roll(1, 0)[..., lo:hi]
        st = None; ps = []; F_, H1, O = [], [], []
        with torch.no_grad():
            for t in range(0, L, 5000):
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    o, st = model(x[:, t:t + 5000], st)
                ps.append(o.float()[..., :2])
                if cap: F_.append(store['f'].float()); H1.append(store['h1'].float()); O.append(store['o'].float())
        out[i:i + 16] = torch.cat(ps, 1).cpu().numpy()
        if cap:
            F_ = torch.cat(F_, 1); H1 = torch.cat(H1, 1); O = torch.cat(O, 1)
            for j, s in enumerate(b):
                m = VM[s] * (np.arange(L) >= 1099); r = np.flatnonzero(m > 0.05); r = r[rs.rand(len(r)) < 0.5]
                rt = torch.from_numpy(r).to(dev)
                reps['f'].append(F_[j, rt].cpu().numpy()); reps['h1'].append(H1[j, rt].cpu().numpy()); reps['o'].append(O[j, rt].cpu().numpy())
                for k in (50, 200, 1000): reps[f'o{k}'].append(O[j, rt - k].cpu().numpy())
                reps['x'].append(x[j, rt].cpu().numpy()); meta.append(np.c_[np.full(len(r), s), r])
    for h in (h1, h2, h3): h.remove()
    return out, ({k: np.concatenate(v) for k, v in reps.items()}, np.concatenate(meta)) if cap else None
def score_ids(P, ids, sel=None):
    ys, ps, ws = [], [], []
    for j, s in enumerate(ids):
        if sel is not None and not sel[j]: continue
        m = VM[s] * (np.arange(L) >= 99); k = m > 0; ys.append(np.asarray(VY[s])[k]); ps.append(P[j][k]); ws.append(m[k])
    return wp(np.concatenate(ys).astype(np.float32), np.concatenate(ps), np.concatenate(ws))
# ---------------- (A) permutation importance
ONLYC = len(sys.argv) > 1 and sys.argv[1] in ('C', 'D')
P0, (R, META) = run(ALL, cap=True); bg = big(ALL); base = score_ids(P0, ALL); base_b = score_ids(P0, ALL, bg); base_o = score_ids(P0, ALL, ~bg)
print(f'(A) base score on {len(ALL)} valid seqs: all {base:.4f} | large tick {base_b:.4f} | other regimes {base_o:.4f}')
G = [('i0 bid prices', 0, 11), ('i0 ask prices', 11, 22), ('i0 bid volumes', 22, 33), ('i0 ask volumes', 33, 44), ('i0 trade price', 44, 48), ('i0 trade volume', 48, 52),
     ('i1 prices', 52, 74), ('i1 volumes', 74, 96), ('i1 trades', 96, 104)] + [(f'a{k}', 104 + k, 105 + k) for k in range(8)]
for nm, lo, hi in ([] if ONLYC else G):
    P, _ = run(ALL, perm=(lo, hi))
    print(f'   swap {nm:16s}: all {score_ids(P, ALL) - base:+.4f} | large tick {score_ids(P, ALL, bg) - base_b:+.4f} | other {score_ids(P, ALL, ~bg) - base_o:+.4f}', flush=True)
# ---------------- (B) lag importance via gradients
print('(B) share of the output sensitivity coming from inputs k rows back (|grad x input std|, 48 seqs x 3 anchor rows)')
fstd = torch.from_numpy(np.asarray(VX[ALL[:32]]).astype(np.float32).reshape(-1, NF).std(0)).to(dev) + 1e-3
W = 2048; prof = {True: np.zeros(W), False: np.zeros(W)}
for anchor in (() if ONLYC else (8000, 13000, 18000)):
    b = ALL[rs.choice(len(ALL), 48, replace=False)]; x = torch.from_numpy(np.asarray(VX[b])).to(dev).float()
    with torch.no_grad():
        st = None
        for t in range(0, anchor - W, 4000):
            _, st = model(x[:, t:min(t + 4000, anchor - W)], st)
    xw = x[:, anchor - W:anchor + 1].clone().requires_grad_(True)
    o, _ = model(xw, st); o[:, -1, :2].sum().backward()
    g = (xw.grad.abs() * fstd).sum(-1).detach().cpu().numpy()[:, ::-1][:, :W]       # (48, W) lag 0..W-1
    bb = big(b)
    for flag in (True, False):
        if (bb == flag).any(): prof[flag] += g[bb == flag].sum(0)
for flag, nm in (() if ONLYC else ((True, 'large tick'), (False, 'other regimes'))):
    p = prof[flag] / prof[flag].sum(); c = lambda a, b_: p[a:b_].sum()
    print(f'   {nm:13s}: lag 0 {c(0, 1):.3f} | 1-5 {c(1, 6):.3f} | 6-20 {c(6, 21):.3f} | 21-100 {c(21, 101):.3f} | 101-500 {c(101, 501):.3f} | 501-2047 {c(501, W):.3f}')
# ---------------- (C) probes
yA = []; wA = []
for s, r in META: pass
Y_ = np.stack([np.asarray(VY[s])[r] for s, r in META]).astype(np.float32); W_ = np.array([VM[s][r] for s, r in META], np.float32)
POS = {int(s): j for j, s in enumerate(ALL)}; P_ = np.stack([P0[POS[int(s)]][r] for s, r in META])
inA = np.isin(META[:, 0], A_ids); inB = ~inA
print(f'(C) probes: {inA.sum()} fit rows (V1 half), {inB.sum()} test rows (V2 half); model output on test rows {wp(Y_[inB], P_[inB], W_[inB]):.4f}')
def ridge(Z, name):
    """weighted ridge on [model output, Z] -> y; fit on V1 half, test on V2 half; gain over the model output alone"""
    out = []
    for t in range(2):
        y = np.clip(Y_[:, t], -2, 2).astype(np.float64); w = (np.abs(y) * W_).astype(np.float64)
        F = np.c_[P_[:, t], Z].astype(np.float64) if Z is not None else P_[:, [t]].astype(np.float64)
        mu = (F[inA] * w[inA, None]).sum(0) / w[inA].sum(); F = F - mu; sd = np.sqrt((F[inA] ** 2 * w[inA, None]).sum(0) / w[inA].sum()) + 1e-6; F = F / sd
        A = F[inA] * np.sqrt(w[inA, None]); b = (y[inA] - (y[inA] * w[inA]).sum() / w[inA].sum()) * np.sqrt(w[inA])
        best = None
        for lam in (1e2, 1e3, 1e4, 1e5):
            beta = np.linalg.solve(A.T @ A + lam * np.eye(F.shape[1]), A.T @ b); pr = F[inB] @ beta
            yy = y[inB]; ww = w[inB]; my, mp = (ww * yy).sum() / ww.sum(), (ww * pr).sum() / ww.sum()
            c = (ww * (yy - my) * (pr - mp)).sum() / np.sqrt((ww * (yy - my) ** 2).sum() * (ww * (pr - mp) ** 2).sum())
            best = c if best is None else max(best, c)
        out.append(best)
    return float(np.mean(out))
if len(sys.argv) > 1 and sys.argv[1] == 'D':
    b0 = ridge(None, 'model output only')
    print(f'(D) linear residual probes, test half: model output alone (refit) {b0:.4f}')
    for Z, nm in ((R['x'], '+ raw current row (112)'), (R['f'], '+ encoder output (current row)'), (R['h1'], '+ state after layer 1'), (R['o'], '+ final state'),
                  (np.c_[R['o50'], R['o200'], R['o1000']], '+ final states 50/200/1000 rows back'), (np.c_[R['o'], R['o50'], R['o200'], R['o1000'], R['x']], '+ everything')):
        print(f'   {nm:40s}: {ridge(Z, nm):.4f} ({ridge(Z, nm) - b0:+.4f})', flush=True)
    sys.exit()
def probe(Z, name, epochs=6):
    Z = torch.from_numpy(Z.astype(np.float32)); mu, sd = Z[inA].mean(0), Z[inA].std(0) + 1e-4; Z = (Z - mu) / sd
    y = torch.from_numpy(np.clip(Y_, -2, 2)); w = torch.from_numpy(W_)
    net = nn.Sequential(nn.Linear(Z.shape[1], 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 2)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4); ia = np.flatnonzero(inA); best = -1
    for ep in range(epochs):
        net.train(); rs.shuffle(ia)
        for k in range(0, len(ia), 4096):
            j = ia[k:k + 4096]; zz, yy, ww = Z[j].to(dev), y[j].to(dev), w[j].to(dev)
            loss = ((net(zz) - yy) ** 2 * yy.abs() * ww[:, None]).mean(); opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad(): pb = net(Z[inB].to(dev)).cpu().numpy()
        best = max(best, wp(Y_[inB], pb, W_[inB]))
    print(f'   probe on {name:38s}: {best:.4f}', flush=True)
probe(R['x'], 'raw current row only (112)')
probe(R['f'], 'encoder output, current row only')
probe(R['h1'], 'after recurrent layer 1')
probe(R['o'], 'final state (what the head sees)')
probe(np.c_[R['o'], R['o50'], R['o200'], R['o1000']], 'final state + states 50/200/1000 back')
probe(np.c_[R['o'], R['x']], 'final state + raw current row')
probe(np.c_[R['o'], P_], 'final state + model output')
