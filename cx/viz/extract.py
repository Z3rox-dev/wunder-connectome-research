"""Faithful debugging data for the model observatory page, from one checkpoint, on CPU (GPUs stay with training).
usage: python viz/extract.py <checkpoint name, e.g. VAlx_s96_last> <out dir>
Everything is measured on V2 sequences (never seen by the forward-proxy runs). No per-unit normalisation, no gamma,
no cherry-picked windows: windows are the sequence start (rows 0-599, incl. the 99 warm-up rows) and one random window.
writes: meta.json, win_<s>_<w>.txt (base64 uint8 activations, shared scale per block, saturation coded),
        tracks.txt (base64 f32 min/max envelopes over all 20000 rows), mind.txt, weights.txt"""
import sys, json, time, base64, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, '/workspace/cx'); from common import *
torch.set_num_threads(12); torch.manual_seed(0)
NAME, OUT = sys.argv[1], sys.argv[2]
ck = torch.load(f'/workspace/cx/runs/{NAME}.pt', weights_only=False, map_location='cpu')
model = Net(ck['dscale'], **ck['cfg']); model.load_state_dict(ck['sd']); model.eval()
cfg = ck['cfg']; H = model.rnn.H; NL = len(model.rnn.cells); E1 = cfg['sside']; E2 = cfg['hier']; NB = cfg['dist']
assert NL == 2 and model.has_sside and model.hier, 'page layout assumes the 2-layer sside+hier minGRU family'
SXD = model.sxd; NT = len(model.feat.sx)
VX, VY = load('valid'); VM = np.load(D + 'valid_m.npy', mmap_mode='r'); UV = np.load(D + 'valid_unit.npy'); sp = splits()
UNITS = [0.125, 0.241, 0.469, 0.657]
reg_of = lambda ids: np.array([int(np.argmin([abs(UV[i] - u) for u in UNITS])) for i in ids])
rs = np.random.RandomState(1)
t00 = time.time()
def log(*a): print(f'[{time.time() - t00:6.0f}s]', *a, flush=True)
b64 = lambda a, f: open(f'{OUT}/{f}', 'w').write(base64.b64encode(np.ascontiguousarray(a).tobytes()).decode())

# ---------------------------------------------------------------- exact activations via hooks
store = {}
def put(k): return lambda m, a, r: store.setdefault(k, []).append(r)
model.feat.register_forward_hook(lambda m, a, r: store.setdefault('feat', []).append(r))
model.sside_lin.register_forward_hook(put('side')); model.hier_lin.register_forward_hook(put('hier'))
if SXD: model.sx_proj.register_forward_hook(put('sx'))
model.rnn.inp.register_forward_hook(put('s0'))
model.rnn.n1[1].register_forward_pre_hook(lambda m, a: store.setdefault('s1', []).append(a[0]))   # residual stream entering layer 2
model.rnn.register_forward_hook(lambda m, a, r: store.setdefault('o', []).append(r[0]))           # stream the head reads
for i, c in enumerate(model.rnn.cells):
    c.lin.register_forward_hook(put(f'k{i}'))
    c.out.register_forward_pre_hook(lambda m, a, i=i: store.setdefault(f'h{i}', []).append(a[0]))
# blocks shown per row: (key, width, kind, fixed scale or None); div = signed, seq = 0..S
BLOCKS = [('x', NF, 'div', None), ('d', NF, 'div', 5.0), ('um', 176, 'div', 5.0)] + ([('sxf', SXD, 'div', None)] if SXD else []) + \
         [('side', 4 * E1, 'div', None), ('hier', 2 * E2, 'div', None)] + ([('sx', 16, 'div', None)] if SXD else []) + \
         [('s0', H, 'div', None), ('z1', H, 'seq', 1.0), ('h1', H, 'seq', None), ('s1', H, 'div', None), ('z2', H, 'seq', 1.0), ('h2', H, 'seq', None), ('o', H, 'div', None), ('pr', 2 * NB, 'seq', 1.0)]

def run(ids, CH=1000):
    """full 20000-row pass with state carry; returns dict key -> (B, L, width) float32 for every block + p (B,L,2)"""
    x = torch.from_numpy(np.asarray(VX[ids])).float(); st = None; acc = {}
    for t in range(0, L, CH):
        store.clear()
        with torch.no_grad(): out, st = model(x[:, t:t + CH], st)
        f = store['feat'][0]
        cur = {'p': out[..., :2], 'pr': out[..., 2:].view(*out.shape[:2], 2, NB).softmax(-1).flatten(-2),
               'x': f[..., :NF], 'd': f[..., NF:2 * NF], 'um': f[..., 2 * NF:400],
               'side': F.gelu(store['side'][0]).flatten(-2), 'hier': torch.cat([F.gelu(store['hier'][0]), F.gelu(store['hier'][1])], -1),
               's0': store['s0'][0], 's1': store['s1'][0], 'o': store['o'][0]}
        if SXD: cur['sxf'] = f[..., 400:]; cur['sx'] = F.gelu(store['sx'][0])
        for i in range(NL): cur[f'z{i + 1}'] = torch.sigmoid(store[f'k{i}'][0][..., :H]); cur[f'h{i + 1}'] = store[f'h{i}'][0]
        for k, v in cur.items(): acc.setdefault(k, []).append(v.float().numpy())
    return {k: np.concatenate(v, 1) for k, v in acc.items()}

def wp_acc():
    return np.zeros(6)            # sum w, wy, wp, wyy, wpp, wyp
def wp_add(a, y, p, w):
    y = np.clip(y, -CLIP, CLIP).astype(np.float64); p = np.clip(p, -CLIP, CLIP).astype(np.float64); w = (np.abs(y) * w).astype(np.float64)
    a += [w.sum(), (w * y).sum(), (w * p).sum(), (w * y * y).sum(), (w * p * p).sum(), (w * y * p).sum()]
def wp_val(a):
    s, sy, sp_, syy, spp, syp = a
    if s <= 0: return None
    my, mp = sy / s, sp_ / s; vy, vp = syy / s - my * my, spp / s - mp * mp
    return float((syp / s - my * mp) / np.sqrt(max(vy * vp, 1e-30)))

meta = dict(run=NAME, cfg={k: v for k, v in cfg.items() if v not in (0, '', None, False) or k in ('hid', 'layers')}, params=int(sum(p.numel() for p in model.parameters())),
            H=H, layers=NL, E1=E1, E2=E2, NB=NB, NT=NT, taus=model.feat.sx, units=UNITS, hist=ck.get('hist', []),
            bins_c=[(model.m1[t] / model.m0[t].clamp_min(1e-6)).numpy().round(4).tolist() for t in range(2)])
COLS = []
for ins in ('i0', 'i1'):
    COLS += [f'{ins} prezzo bid {k}' for k in range(11)] + [f'{ins} prezzo ask {k}' for k in range(11)] + [f'{ins} volume bid {k}' for k in range(11)] + [f'{ins} volume ask {k}' for k in range(11)]
    COLS += [f'{ins} trade prezzo {k}' for k in range(4)] + [f'{ins} trade volume {k}' for k in range(4)]
COLS += ['a0 log intervallo tra righe', 'a1 variazione di a0', 'a2 attività lenta', 'a3 attività lenta', 'a4 derivata', 'a5 tempo da ultimo trade i0', 'a6 tempo da ultimo cambio quote i0', 'a7 righe da ultimo evento i1']
meta['cols'] = COLS
GRP = [('i0 prezzi bid', 0, 11), ('i0 prezzi ask', 11, 22), ('i0 volumi bid', 22, 33), ('i0 volumi ask', 33, 44), ('i0 trade', 44, 52),
       ('i1 prezzi bid', 52, 63), ('i1 prezzi ask', 63, 74), ('i1 volumi bid', 74, 85), ('i1 volumi ask', 85, 96), ('i1 trade', 96, 104),
       ('a0-a4 ritmo e attività', 104, 109), ('a5 tempo da ultimo trade', 109, 110), ('a6 tempo da cambio quote', 110, 111), ('a7 eventi i1', 111, 112)]
meta['groups'] = [[g, a, b] for g, a, b in GRP]
# names of every unit in every block (for hover)
UMN = []
for nm in ('i0 bid', 'i0 ask', 'i1 bid', 'i1 ask'): UMN += [f'unmix {nm} comp {c} livello' for c in range(11)] + [f'unmix {nm} comp {c} variazione' for c in range(11)] + [f'unmix {nm} comp {c} evento ±1' for c in range(11)] + [f'unmix {nm} comp {c} evento × dominanza' for c in range(11)]
SXN = []
for tau in model.feat.sx: SXN += [f'{c} − media lenta τ{int(tau)}' for c in COLS] + [f'attività |Δ| {c} τ{int(tau)}' for c in COLS]
meta['unit_names'] = {'x': COLS, 'd': [f'Δ {c} (scalata, tagliata a ±5)' for c in COLS], 'um': UMN, 'sxf': SXN}

# ---------------------------------------------------------------- pass 1: 160 V2 sequences -> statistics, scores, mind map
v2 = sp['v2']; R2 = reg_of(v2)
ids_all = np.concatenate([rs.choice(v2[R2 == r], min(40, (R2 == r).sum()), replace=False) for r in range(4)]); ids_all.sort()
REG_ALL = reg_of(ids_all)
U = {k: dict(n=0, s=np.zeros(w), ss=np.zeros(w), mn=np.full(w, np.inf), mx=np.full(w, -np.inf), off=np.zeros(w), lo=np.zeros(w), hi=np.zeros(w), nan=0) for k, w, _, _ in BLOCKS}
NPB = 20; PB = L // NPB
posacc = {r: [[wp_acc(), wp_acc()] for _ in range(NPB)] for r in range(4)}
POSK = ['h1', 'h2', 'z1', 'z2']
posm = {k: np.zeros((4, NPB)) for k in POSK + ['orms', 'ent0'] + [f'ea{j}' for j in range(NT)] + [f'dev{j}' for j in range(NT)]}; posn = np.zeros((4, NPB))
seq_scores = []
calib = {r: {t: [] for t in range(2)} for r in range(4)}
bins_use = np.zeros((4, 2, NB)); arg_use = np.zeros((4, 2, NB)); ent_h = np.zeros((4, 40))
dens = np.zeros((4, 2, 48, 48))
zlog = {i: np.zeros((2, H)) for i in (1, 2)}; zsum = {i: np.zeros((2, H)) for i in (1, 2)}; zcnt = np.zeros(2)
clip_x = np.zeros(NF); n_rows = 0
rows_o, rows_meta = [], []; PER = 150
for b0 in range(0, len(ids_all), 8):
    ids = ids_all[b0:b0 + 8]; R = run(ids)
    live = np.arange(L) >= WARM
    for k, w, kind, _ in BLOCKS:
        a = R[k][:, WARM:].reshape(-1, w).astype(np.float64); u = U[k]
        u['nan'] += int((~np.isfinite(a)).sum()); a = np.nan_to_num(a)
        u['n'] += len(a); u['s'] += a.sum(0); u['ss'] += (a * a).sum(0); u['mn'] = np.minimum(u['mn'], a.min(0)); u['mx'] = np.maximum(u['mx'], a.max(0))
        u['off'] += (np.abs(a) < 1e-3).sum(0)
        if k.startswith('z'): u['lo'] += (a < 1e-3).sum(0); u['hi'] += (a > 1 - 1e-3).sum(0)
        if k in ('d', 'um'): u['hi'] += (np.abs(a) >= 5 - 1e-4).sum(0)
    xa = np.abs(R['x'][:, WARM:]).reshape(-1, NF); clip_x += (xa >= 2.32).sum(0); n_rows += len(xa)
    ent = -(R['pr'].reshape(*R['pr'].shape[:2], 2, NB) * np.log(R['pr'].reshape(*R['pr'].shape[:2], 2, NB) + 1e-12)).sum(-1)    # (B,L,2)
    for j, s in enumerate(ids):
        r = REG_ALL[b0 + j]; x = np.asarray(VX[s]); y = np.asarray(VY[s]).astype(np.float32); m = np.asarray(VM[s]).astype(np.float32); P = R['p'][j]
        mm = m * live
        acc = [wp_acc(), wp_acc()]
        for t in range(2): wp_add(acc[t], y[:, t], P[:, t], mm)
        seq_scores.append([int(s), int(r), round(float(np.mean([wp_val(a) for a in acc])), 5), round(float((np.abs(np.clip(y, -2, 2)) * mm[:, None]).sum()), 1), int(mm.sum())])
        for q in range(NPB):
            sl = slice(q * PB, (q + 1) * PB)
            for t in range(2): wp_add(posacc[r][q][t], y[sl, t], P[sl, t], mm[sl])
            for k in POSK: posm[k][r, q] += R[k][j, sl].mean()
            posm['orms'][r, q] += np.sqrt((R['o'][j, sl] ** 2).mean()); posm['ent0'][r, q] += ent[j, sl, 0].mean()
            for jt in range(NT):
                posm[f'dev{jt}'][r, q] += np.abs(R['sxf'][j, sl, 2 * jt * NF:(2 * jt + 1) * NF]).mean(); posm[f'ea{jt}'][r, q] += R['sxf'][j, sl, (2 * jt + 1) * NF:(2 * jt + 2) * NF].mean()
            posn[r, q] += 1
        sc = mm > 0
        for t in range(2): calib[r][t].append(np.c_[P[sc, t], y[sc, t], mm[sc]])
        prr = R['pr'][j].reshape(L, 2, NB)
        bins_use[r] += prr[sc].sum(0);
        for t in range(2): arg_use[r, t] += np.bincount(prr[sc, t].argmax(-1), minlength=NB)
        ent_h[r] += np.histogram(ent[j, sc, 0], 40, (0, np.log(NB)))[0]
        for t in range(2): dens[r, t] += np.histogram2d(np.clip(P[sc, t], -2.99, 2.99), np.clip(y[sc, t], -2.99, 2.99), 48, [[-3, 3], [-3, 3]], weights=mm[sc])[0]
        ev = x[:, 110] < -5
        for i in (1, 2):
            z = R[f'z{i}'][j]
            for e in (0, 1):
                se = live & (ev == bool(e)); zsum[i][e] += z[se].sum(0); zlog[i][e] += np.log1p(-np.clip(z[se], 0, 1 - 1e-6)).sum(0)
        for e in (0, 1): zcnt[e] += (live & (ev == bool(e))).sum()
        rr = np.flatnonzero(sc)
        if len(rr) > PER: rr = np.sort(rs.choice(rr, PER, replace=False))
        lastev = np.maximum.accumulate(np.where(ev, np.arange(L), -1)); since = np.arange(L) - lastev
        rows_o.append(R['o'][j, rr]); rows_meta.append(np.c_[np.full(len(rr), s), rr, np.full(len(rr), r), y[rr], P[rr], m[rr], since[rr]])
    log('pass1', b0 + len(ids), '/', len(ids_all))
    del R

# unit statistics + anomaly flags
ustats = {}
for k, w, kind, _ in BLOCKS:
    u = U[k]; mu = u['s'] / u['n']; sd = np.sqrt(np.maximum(u['ss'] / u['n'] - mu * mu, 0))
    ustats[k] = dict(mean=mu.round(5).tolist(), std=sd.round(5).tolist(), min=u['mn'].round(4).tolist(), max=u['mx'].round(4).tolist(),
                     off=(u['off'] / u['n']).round(5).tolist(), lo=(u['lo'] / u['n']).round(5).tolist(), hi=(u['hi'] / u['n']).round(5).tolist(), nan=u['nan'], n=int(u['n']))
meta['ustats'] = ustats
meta['clip_x'] = (clip_x / n_rows).round(5).tolist()
meta['seq_scores'] = seq_scores
meta['pos'] = dict(bucket=PB, score={r: [[wp_val(posacc[r][q][t]) for t in range(2)] for q in range(NPB)] for r in range(4)},
                   weight={r: [float(posacc[r][q][0][0]) for q in range(NPB)] for r in range(4)},
                   **{k: (posm[k] / np.maximum(posn, 1)).round(5).tolist() for k in posm})
cal = {}
for r in range(4):
    cal[r] = {}
    for t in range(2):
        A = np.concatenate(calib[r][t]); o = np.argsort(A[:, 0]); A = A[o]; cw = np.cumsum(A[:, 2]); edges = np.searchsorted(cw, np.linspace(0, cw[-1], 21)[1:-1])
        out = []
        for part in np.split(A, edges):
            if len(part) < 5: continue
            w = part[:, 2]; my = (w * part[:, 1]).sum() / w.sum(); vy = (w * (part[:, 1] - my) ** 2).sum() / w.sum()
            out.append([float((w * part[:, 0]).sum() / w.sum()), float(my), float(np.sqrt(vy / len(part))), int(len(part))])
        cal[r][t] = out
meta['calib'] = cal
meta['bins_use'] = (bins_use / bins_use.sum(-1, keepdims=True)).round(5).tolist(); meta['arg_use'] = (arg_use / arg_use.sum(-1, keepdims=True)).round(5).tolist()
meta['ent_hist'] = ent_h.tolist(); meta['dens'] = dens.round(1).tolist()
mem = {}
for i in (1, 2):
    hl = lambda lr: np.clip(np.log(0.5) / np.minimum(lr, -1e-9), 0, 1e6)
    mem[f'L{i}'] = dict(halflife=hl((zlog[i][0] + zlog[i][1]) / zcnt.sum()).round(2).tolist(), z_quiet=(zsum[i][0] / zcnt[0]).round(5).tolist(), z_event=(zsum[i][1] / max(zcnt[1], 1)).round(5).tolist())
meta['memory'] = mem; meta['event_share'] = float(zcnt[1] / zcnt.sum())
log('stats done')

# mind map (PCA + t-SNE of the stream the head reads)
O = np.concatenate(rows_o); MM = np.concatenate(rows_meta)
Oc = O - O.mean(0); _, S_, Vt = np.linalg.svd(Oc[rs.choice(len(Oc), min(20000, len(Oc)), replace=False)], full_matrices=False)
pc = Oc @ Vt[:3].T; meta['pca_var'] = ((S_ ** 2) / (S_ ** 2).sum())[:10].round(4).tolist()
from sklearn.manifold import TSNE
nt = min(9000, len(O)); ti = np.sort(rs.choice(len(O), nt, replace=False))
ts = TSNE(3, perplexity=40, init='pca', learning_rate='auto', random_state=0, n_jobs=8).fit_transform(Oc[ti] @ Vt[:50].T)
def box(a): a = a - np.median(a, 0); return (a / np.percentile(np.abs(a), 99)).astype(np.float32)
tsf = np.full((len(O), 3), np.nan, np.float32); tsf[ti] = box(ts)
mind = np.c_[box(pc), tsf, MM[:, 3:5], MM[:, 5:7], MM[:, 7], MM[:, 8], MM[:, 2], MM[:, 1]].astype(np.float32)
b64(mind, 'mind.txt'); meta['mind'] = dict(n=len(mind), cols=['px', 'py', 'pz', 'tx', 'ty', 'tz', 'y0', 'y1', 'p0', 'p1', 'w', 'since', 'regime', 'pos'])
log('mind map saved')

# ---------------------------------------------------------------- pass 2: 8 replay sequences (per regime: one random, the worst), windows + full tracks
SS = np.array(seq_scores)
rep = []
for r in range(4):
    sel = SS[SS[:, 1] == r]; ok = sel[sel[:, 3] >= np.percentile(sel[:, 3], 25)]
    worst = int(ok[np.argmin(ok[:, 2]), 0]); cand = [int(v) for v in sel[:, 0] if int(v) != worst]; rnd = int(rs.choice(cand))
    rep += [(rnd, r, 'casuale'), (worst, r, 'peggiore')]
R = run(np.array([s for s, _, _ in rep]))
W = 600
win_starts = []
for j in range(len(rep)): win_starts.append([0, int(rs.randint(1000, L - W) // 10 * 10)])
# one shared scale per block (p99.9 of |a| over all windows shown), fixed bounds where the model itself clamps
scales = {}
for k, w, kind, fs in BLOCKS:
    if fs is not None: scales[k] = fs; continue
    vals = np.concatenate([np.abs(R[k][j, a:a + W]).ravel() for j in range(len(rep)) for a in win_starts[j]])
    scales[k] = float(np.percentile(vals, 99.9)) or 1.0
def quant(a, kind, S):
    q = np.zeros(a.shape, np.uint8); fin = np.isfinite(a)
    if kind == 'div':
        q[fin] = np.clip(np.round(128 + 126 * a[fin] / S), 1, 255).astype(np.uint8)
        q[fin & (a > S)] = 255; q[fin & (a < -S)] = 1
    else:
        q[fin] = np.clip(np.round(2 + 252 * a[fin] / S), 2, 255).astype(np.uint8)        # 2 = 0, 254 = S
        q[fin & (a > S)] = 255; q[fin & (a < 0)] = 1
    return q
meta['blocks'] = [dict(k=k, n=w, kind=kind, S=scales[k], fixed=fs is not None) for k, w, kind, fs in BLOCKS]
meta['row_width'] = int(sum(w for _, w, _, _ in BLOCKS)); meta['W'] = W
meta['replay'] = []
TR = ['y0', 'y1', 'p0', 'p1', 'h1', 'h2', 'z1', 'z2', 'orms', 'ent0'] + [f'ea{j}' for j in range(NT)]
meta['tracks'] = dict(names=TR, bucket=10)
trk = []
for j, (s, r, kind_) in enumerate(rep):
    x = np.asarray(VX[s]).astype(np.float32); y = np.asarray(VY[s]).astype(np.float32); m = np.asarray(VM[s]).astype(np.float32); P = R['p'][j]
    for wi, a in enumerate(win_starts[j]):
        buf = np.concatenate([quant(R[k][j, a:a + W], kind, scales[k]) for k, w, kind, _ in BLOCKS], 1)
        b64(buf, f'win_{j}_{wi}.txt')
    ent0 = -(R['pr'][j, :, :NB] * np.log(R['pr'][j, :, :NB] + 1e-12)).sum(-1)
    full = dict(y0=y[:, 0], y1=y[:, 1], p0=P[:, 0], p1=P[:, 1], h1=R['h1'][j].mean(-1), h2=R['h2'][j].mean(-1), z1=R['z1'][j].mean(-1), z2=R['z2'][j].mean(-1),
                orms=np.sqrt((R['o'][j] ** 2).mean(-1)), ent0=ent0, **{f'ea{jt}': R['sxf'][j, :, (2 * jt + 1) * NF:(2 * jt + 2) * NF].mean(-1) for jt in range(NT)})
    env = np.stack([np.stack([full[k].reshape(-1, 10).min(1), full[k].reshape(-1, 10).max(1)]) for k in TR]).astype(np.float32)   # (ntr, 2, 2000)
    trk.append(env)
    mm = m * (np.arange(L) >= WARM); acc = [wp_acc(), wp_acc()]
    for t in range(2): wp_add(acc[t], y[:, t], P[:, t], mm)
    wins = []
    for a in win_starts[j]:
        sl = slice(a, a + W)
        wins.append(dict(start=a, y=y[sl].round(4).tolist(), p=P[sl].round(4).tolist(), m=m[sl].astype(int).tolist(), ev=(x[sl, 110] < -5).astype(int).tolist()))
    meta['replay'].append(dict(seq=int(s), regime=int(r), kind=kind_, score=float(np.mean([wp_val(v) for v in acc])), wins=wins,
                               mcount=(mm.reshape(-1, 10).sum(1)).astype(int).tolist(), evcount=(x[:, 110] < -5).reshape(-1, 10).sum(1).astype(int).tolist()))
b64(np.stack(trk), 'tracks.txt')
log('windows + tracks saved', [(s, r, k) for s, r, k in rep])

# chunk consistency: same 8 sequences with an odd chunk size; the outputs should only differ by float noise
x8 = np.array([s for s, _, _ in rep]); P1 = R['p']; del R
store.clear()
xt = torch.from_numpy(np.asarray(VX[x8])).float(); st = None; outs = []
for t in range(0, L, 137):
    store.clear()
    with torch.no_grad(): o_, st = model(xt[:, t:t + 137], st)
    outs.append(o_[..., :2].numpy())
store.clear()
dP = np.abs(np.concatenate(outs, 1) - P1)[:, WARM:]
meta['chunk'] = dict(a=1000, b=137, max=float(dP.max()), p999=float(np.percentile(dP, 99.9)), mean=float(dP.mean()), n_big=int((dP > 1e-2).sum()), n=int(dP.size),
                     hist=np.histogram(np.log10(dP.ravel() + 1e-12), 24, (-10, 2))[0].tolist())
log('chunk check', meta['chunk']['max'], meta['chunk']['n_big'])

# ---------------------------------------------------------------- where it looks: |grad x std| by input group and lag (same method as before)
fstd = torch.from_numpy(np.asarray(VX[v2[:40]]).astype(np.float32).reshape(-1, NF).std(0) + 1e-3)
LW = 2048; LE = [0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048]
sal = np.zeros((4, len(GRP), len(LE) - 1)); sal_lag = np.zeros((4, LW))
for r in range(4):
    pool = v2[R2 == r]; ids = rs.choice(pool, min(12, len(pool)), replace=False)
    for frac in (0.35, 0.6, 0.85):
        x = torch.from_numpy(np.asarray(VX[ids])).float(); m = np.asarray(VM[ids]).astype(np.float32); anchors = []
        for j in range(len(ids)):
            c = np.flatnonzero(m[j, int(frac * L) - 500:int(frac * L) + 500] > 0); anchors.append(int(frac * L) - 500 + (int(c[len(c) // 2]) if len(c) else 500))
        a0 = min(anchors) - LW; a1 = max(anchors) + 1; st = None
        with torch.no_grad():
            for t in range(0, a0, 1000): store.clear(); _, st = model(x[:, t:min(t + 1000, a0)], st)
        xw = x[:, a0:a1].clone().requires_grad_(True); store.clear(); o_, _ = model(xw, st); store.clear()
        torch.stack([o_[j, anchors[j] - a0, :2].sum() for j in range(len(ids))]).sum().backward()
        g = (xw.grad.abs() * fstd).numpy()
        for j in range(len(ids)):
            gj = g[j, anchors[j] - a0 - LW + 1:anchors[j] - a0 + 1][::-1]; sal_lag[r] += gj.sum(1)
            for gi, (_, lo, hi) in enumerate(GRP):
                for li in range(len(LE) - 1): sal[r, gi, li] += gj[LE[li]:LE[li + 1], lo:hi].sum()
    log('saliency', r)
meta['saliency'] = dict(lag_edges=LE, grid=(sal / sal.sum((1, 2), keepdims=True)).round(5).tolist(), lag=[(v / v.sum()).round(6).tolist() for v in sal_lag])

# ---------------------------------------------------------------- weights (raw) + diagnostics + exact edges for the 3D view
sd = {k: v.float() for k, v in model.state_dict().items()}
mats = [('sside_lin.weight', 'Encoder di lato · 88 ingressi del libro → 48'), ('hier_lin.weight', 'Encoder di strumento · [bid 48, ask 48, trade 16] → 128')]
if SXD: mats.append(('sx_proj.weight', f'Contesto lento · {SXD} → 16'))
mats += [('rnn.inp.weight', 'Proiezione d\'ingresso · 288 → 192')]
for i in range(NL):
    mats += [(f'rnn.cells.{i}.lin.weight', f'Strato {i + 1} · porte (righe 0–191) e candidato (192–383)'), (f'rnn.cells.{i}.out.weight', f'Strato {i + 1} · memoria → flusso'), (f'rnn.mlps.{i}.0.weight', f'Strato {i + 1} · MLP a porte')]
mats.append(('head.weight', 'Testa · 192 → 2 obiettivi × 15 classi'))
wb, wm, off = [], [], 0
for k, title in mats:
    w = sd[k].numpy(); mx = float(np.abs(w).max()); q = (np.clip(np.round(128 + 127 * w / mx), 1, 255)).astype(np.uint8)
    h, _ = np.histogram(w, 81, (-mx, mx)); cn = np.linalg.norm(w, axis=0); rn = np.linalg.norm(w, axis=1)
    wm.append(dict(k=k, title=title, shape=list(w.shape), off=off, max=mx, std=float(w.std()), hist=h.tolist(), colnorm=cn.round(5).tolist(), rownorm=rn.round(5).tolist()))
    wb.append(q.ravel()); off += q.size
b64(np.concatenate(wb), 'weights.txt'); meta['weights'] = wm
meta['wdiag'] = dict(ln={k: sd[k].numpy().round(4).tolist() for k in sd if k.startswith('rnn.n') and k.endswith('weight')},
                     sside_sc=sd['sside_sc'].numpy().round(4).tolist(), gate_bias=[sd[f'rnn.cells.{i}.lin.bias'][:H].numpy().round(4).tolist() for i in range(NL)],
                     dscale=np.asarray(ck['dscale']).round(4).tolist())
def topk(Wm, k):
    a = np.abs(Wm).ravel(); idx = np.argpartition(-a, min(k, a.size - 1))[:k]; o_, i_ = np.unravel_index(idx, Wm.shape)
    return [[int(i), int(o), float(Wm[o, i])] for i, o in zip(i_, o_)]
Wh = sd['hier_lin.weight'].numpy(); edges = {}
e_ = []
for ins in range(2):
    full = np.zeros((E2, 4 * E1)); full[:, 2 * ins * E1:(2 * ins + 2) * E1] = Wh[:, :2 * E1]; e_ += [[i, ins * E2 + o, w] for i, o, w in topk(full, 200)]
edges['side>hier'] = e_
Wi = sd['rnn.inp.weight'].numpy()
edges['hier>s0'] = topk(Wi[:, :2 * E2], 400)
if SXD: edges['sx>s0'] = topk(Wi[:, 2 * E2 + 16:], 60)
edges['s0>h1'] = topk(sd['rnn.cells.0.lin.weight'].numpy()[H:], 400)      # on LayerNorm(stream)
edges['h1>s1'] = topk(sd['rnn.cells.0.out.weight'].numpy(), 400)
edges['s1>h2'] = topk(sd['rnn.cells.1.lin.weight'].numpy()[H:], 400)      # on LayerNorm(stream)
edges['h2>o'] = topk(sd['rnn.cells.1.out.weight'].numpy(), 400)
edges['o>pr'] = topk(sd['head.weight'].numpy(), 240)
meta['edges'] = edges
json.dump(meta, open(f'{OUT}/meta.json', 'w'), separators=(',', ':'), allow_nan=False)
log('done')
