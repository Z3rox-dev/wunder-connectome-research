"""Level-memory features of i0 from the EXACT price decode (absolute quote path inside the sequence) -> scored rows of valid.
usage: python lvl1.py REG [NPROC]     writes /dev/shm/lvl/r{REG}.npz   (CPU only)
Per quote state (bid, ask) and per price level: number of earlier visits, how the earlier visits ended, how long they lasted, volumes left behind, range position."""
import numpy as np, sys, os, time
sys.path.insert(0, '/workspace/cx'); os.chdir('/workspace/cx')
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('MKL_NUM_THREADS', '1')
import torch; torch.set_num_threads(1)
from mirror import Mirror
D = '/workspace/cx/data/'; L, WARM = 20000, 99
UN = np.array([.125, .241, .469, .657]); U = np.load(D + 'valid_unit.npy'); RV = np.argmin(np.abs(U[:, None] - UN[None]), 1)
REG = int(sys.argv[1]); NP = int(sys.argv[2]) if len(sys.argv) > 2 else 16
NF = 44 + 16 + 12 + 80
FN = ['n_q', 'pup_q', 'last_q', 'mlogdur_q', 'lastdur_q', 'since_q',
      'b_vis', 'b_lost', 'b_held', 'b_since', 'b_lastvol', 'b_maxvol',
      'a_vis', 'a_lost', 'a_held', 'a_since', 'a_lastvol', 'a_maxvol',
      'b_wasask', 'a_wasbid',
      'lo20', 'hi20', 'lo100', 'hi100', 'loall', 'hiall',
      'mv1', 'mv2', 'mv3', 'mv4', 'zig', 'net8', 'net32', 'nstay', 'mlogdur',
      'age', 'lvb', 'lva', 'imb', 'dvb_mem', 'dva_mem', 'spread', 'pup_b', 'pup_a',
      'ep_e1', 'ep_n1', 'ep_e1n', 'ep_trimb0', 'ep_buyfrac', 'ep_sellfrac', 'ep_qretb', 'ep_qreta', 'ep_linitb', 'ep_linita', 'ep_trimb1', 'ep_ltr0', 'ep_ltr1', 'ep_dep', 'ep_retimb', 'ep_i1imb',
      'ev_c1', 'ev_r1', 'ev_s1', 'ev_nt4', 'ev_tr4', 'ev_qu4', 'ev_nt16', 'ev_tr16', 'ev_qu16', 'ev_nt64', 'ev_tr64', 'ev_qu64'] + [f'bk_{t}{j}' for t in ('b0', 'a0', 'b1', 'a1', 'im0', 'im1', 'xb', 'xa') for j in range(10)]
assert len(FN) == NF
MR = None; XD = None
def xdec(h):
    global XD
    if XD is None: d = torch.load('/workspace/cx/runs/xdec2_w512.pt', map_location='cpu'); XD = (int(d['K']), {k: v.float() for k, v in d['sd'].items()})
    K, sd = XD; h = torch.from_numpy(h).float()
    for li in (0, 2, 4): h = torch.nn.functional.gelu(torch.nn.functional.linear(h, sd[f'{li}.weight'], sd[f'{li}.bias']))
    return (torch.nn.functional.linear(h, sd['6.weight'], sd['6.bias']).view(-1, 2, 2 * K + 1).argmax(-1) - K).numpy()
def work(s):
    global MR
    if MR is None: MR = Mirror()
    X = np.load(D + 'valid_x.npy', mmap_mode='r'); M = np.load(D + 'valid_m.npy', mmap_mode='r')
    x = np.asarray(X[s]).astype(np.float64); r = int(RV[s])
    mb, ma = MR.dec_px(x[:, :22], r)
    eb = mb[:, 0]; ea = ma[:, 0]; db = -mb[:, 1]; da = -ma[:, 1]
    okp = (np.abs(eb - np.round(eb)) < 1e-6) & (np.abs(db - np.round(db)) < 1e-6) & (np.abs(da - np.round(da)) < 1e-6)
    echo = np.where(np.abs(eb - np.round(eb)) <= np.abs(ea - np.round(ea)), np.round(eb), np.round(ea)).astype(np.int64); echo[0] = 0; db = np.round(db).astype(np.int64); da = np.round(da).astype(np.int64)
    dbid2 = np.zeros(L, np.int64); dask2 = np.zeros(L, np.int64); dbid2[1:] = echo[1:] - (db[1:] - db[:-1]); dask2[1:] = echo[1:] + (da[1:] - da[:-1])
    odd = np.flatnonzero((dbid2 % 2 != 0) | (dask2 % 2 != 0)); nfall = len(odd)
    if nfall:      # inconsistent parity: fall back to the MLP move decoder on those rows
        x32 = x.astype(np.float32); mv = xdec(np.concatenate([x32[odd, :22], x32[odd - 1, :22]], 1)); dask2[odd] = 2 * mv[:, 0]; dbid2[odd] = 2 * mv[:, 1]
    s0 = (db[0] + da[0]) // 2
    bid = np.cumsum(dbid2 // 2); ask = s0 + np.cumsum(dask2 // 2)
    par = float(((ask - bid) * 2 == (db + da)).mean())      # spread identity along the whole path
    vb = MR.dec_vol(x[:, 22:33], r, 0)[:, 1]; va = MR.dec_vol(x[:, 33:44], r, 1)[:, 1]
    vb = np.maximum(vb, 0.0); va = np.maximum(va, 0.0)
    a6 = x[:, 110] < -5
    # ---- quote-episode quantities (agy's WorldLOB5 idea): undecayed sums since the last i0 quote change
    m1b, m1a = MR.dec_px(x[:, 52:74], r); e1 = np.round(m1b[:, 0]); e1[0] = 0; ok1 = float((np.abs(m1b[:, 0] - e1) < 1e-6).mean())
    tv0 = MR.dec_dv(x[:, 48:52], r); tv1 = MR.dec_dv(x[:, 100:104], r)
    buy0 = np.maximum(tv0[:, 0], 0); sell0 = np.maximum(tv0[:, 2], 0); buy1 = np.maximum(tv1[:, 0], 0); sell1 = np.maximum(tv1[:, 2], 0)
    vb1 = np.maximum(MR.dec_vol(x[:, 74:85], r, 2)[:, 1], 0.0); va1 = np.maximum(MR.dec_vol(x[:, 85:96], r, 3)[:, 1], 0.0)
    C = np.concatenate([np.zeros((1, 6)), np.cumsum(np.stack([e1, np.abs(e1) > 0, buy0, sell0, buy1, sell1], 1), 0)], 0)      # C[t + 1] = sum up to row t inclusive
    ch = np.zeros(L, bool); ch[1:] = (bid[1:] != bid[:-1]) | (ask[1:] != ask[:-1])
    st = np.flatnonzero(ch); st = np.concatenate([[0], st]); en = np.concatenate([st[1:], [L]]); K = len(st)
    agree = float((ch & a6).sum() / max(ch.sum(), 1)); cover = float((ch & a6).sum() / max(a6.sum(), 1))
    F = np.zeros((K, 35), np.float32); G = np.zeros((K, 12), np.float32); cau = []; rat = []
    qh = {}; bh = {}; ah = {}
    mids = []; moves = []; sumlog = 0.0
    for k in range(K):
        b = int(bid[st[k]]); a = int(ask[st[k]]); q = (b, a); t0 = int(st[k]); m2 = b + a
        h = qh.get(q)
        if h is None: F[k, 0:6] = (0, .5, 0, 0, -1, -1)
        else: F[k, 0:6] = (h[0], (h[1] + 1.0) / (h[1] + h[2] + 2.0), h[4], h[3] / h[0], np.log1p(h[5]), np.log1p(t0 - h[6]))
        h = bh.get(b)
        if h is None: F[k, 6:12] = (0, 0, 0, -1, -1, -1)
        else: F[k, 6:12] = (h[0], h[1], h[2], np.log1p(t0 - h[3]), np.log1p(h[4]), np.log1p(h[5]))
        h = ah.get(a)
        if h is None: F[k, 12:18] = (0, 0, 0, -1, -1, -1)
        else: F[k, 12:18] = (h[0], h[1], h[2], np.log1p(t0 - h[3]), np.log1p(h[4]), np.log1p(h[5]))
        h = ah.get(b); F[k, 18] = 0 if h is None else h[0]
        h = bh.get(a); F[k, 19] = 0 if h is None else h[0]
        for j, w in enumerate((20, 100, 10 ** 9)):
            seg = mids[-w:] if mids else [m2]
            F[k, 20 + 2 * j] = min(m2 - min(min(seg), m2), 40); F[k, 21 + 2 * j] = min(max(max(seg), m2) - m2, 40)
        for j in range(4): F[k, 26 + j] = moves[-1 - j] if len(moves) > j else 0
        z = 0
        for j in range(len(moves) - 1, 0, -1):
            if moves[j] * moves[j - 1] < 0: z += 1
            else: break
        F[k, 30] = z; F[k, 31] = m2 - mids[-8] if len(mids) >= 8 else 0; F[k, 32] = m2 - mids[-32] if len(mids) >= 32 else 0
        F[k, 33] = np.log1p(k); F[k, 34] = sumlog / k if k else 0
        if cau:
            G[k, 0] = cau[-1]; G[k, 1] = rat[-1]; G[k, 2] = moves[-1] * cau[-1]
            for j, w in enumerate((4, 16, 64)):
                mv_ = np.asarray(moves[-w:]); ca_ = np.asarray(cau[-w:]); G[k, 3 + 3 * j] = ca_.sum(); G[k, 4 + 3 * j] = (mv_ * ca_).sum(); G[k, 5 + 3 * j] = (mv_ * (1 - ca_)).sum()
        # ---- the stay ends: update the memories (causal: used only by later stays)
        if k + 1 < K:
            t1 = int(en[k]); dur = t1 - t0; b2 = int(bid[t1]); a2 = int(ask[t1]); o = np.sign((b2 + a2) - m2); ld = np.log1p(dur); sumlog += ld
            h = qh.get(q)
            if h is None: h = [0, 0, 0, 0.0, 0, 0, 0]; qh[q] = h
            h[0] += 1; h[1] += o > 0; h[2] += o < 0; h[3] += ld; h[4] = o; h[5] = dur; h[6] = t1
            ve = float(vb[t1 - 1]); vmx = float(vb[t0:t1].max())
            h = bh.get(b)
            if h is None: h = [0, 0, 0, 0, 0.0, 0.0]; bh[b] = h
            h[0] += 1; h[1] += b2 < b; h[2] += b2 > b; h[3] = t1; h[4] = ve; h[5] = max(h[5], vmx)
            ve = float(va[t1 - 1]); vmx = float(va[t0:t1].max())
            h = ah.get(a)
            if h is None: h = [0, 0, 0, 0, 0.0, 0.0]; ah[a] = h
            h[0] += 1; h[1] += a2 > a; h[2] += a2 < a; h[3] = t1; h[4] = ve; h[5] = max(h[5], vmx)
            mids.append(m2); moves.append(float(o))
            trd = buy0[t1] if o > 0 else (sell0[t1] if o < 0 else 0.0); qb = va[t1 - 1] if o > 0 else vb[t1 - 1]
            cau.append(1.0 if trd > 0 else 0.0); rat.append(float(np.log1p(trd / max(qb, 1.0))))
    mmid = (bid + ask)[st]; dnx = np.zeros(K, np.int8); dnx[:-1] = np.sign(mmid[1:] - mmid[:-1])
    SV = np.stack([np.log1p(vb[st]), np.log1p(va[st]), (vb[st] - va[st]) / np.maximum(vb[st] + va[st], 1.0), (ask - bid)[st].astype(np.float64), np.log(np.maximum(en - st, 1))], 1).astype(np.float32)
    stays = (st.astype(np.int32), F.copy(), dnx, SV)
    m = np.asarray(M[s]).copy(); m[:WARM] = False; rows = np.flatnonzero(m)
    if len(rows) == 0: return s, None, (okp.mean(), par, agree, cover, K, nfall), stays
    ki = np.searchsorted(st, rows, side='right') - 1
    R = np.zeros((len(rows), NF), np.float32); R[:, :35] = F[ki]
    R[:, 35] = np.log1p(rows - st[ki]); R[:, 36] = np.log1p(vb[rows]); R[:, 37] = np.log1p(va[rows]); R[:, 38] = (vb[rows] - va[rows]) / np.maximum(vb[rows] + va[rows], 1.0)
    R[:, 39] = np.where(F[ki, 10] >= 0, R[:, 36] - F[ki, 10], 0); R[:, 40] = np.where(F[ki, 16] >= 0, R[:, 37] - F[ki, 16], 0)
    s0r = st[ki]; E = C[rows + 1] - C[s0r]                       # sums over the episode, the row of the quote change included
    ib = np.maximum(vb[s0r], 1.0); ia = np.maximum(va[s0r], 1.0)
    R[:, 44] = np.clip(E[:, 0], -40, 40); R[:, 45] = np.log1p(E[:, 1]); R[:, 46] = E[:, 0] / np.sqrt(E[:, 1] + 2.0)
    R[:, 47] = (E[:, 2] - E[:, 3]) / (E[:, 2] + E[:, 3] + 1.0); R[:, 48] = np.minimum(E[:, 2] / ia, 5.0); R[:, 49] = np.minimum(E[:, 3] / ib, 5.0)
    R[:, 50] = np.log((vb[rows] + 1.0) / (ib + 1.0)); R[:, 51] = np.log((va[rows] + 1.0) / (ia + 1.0)); R[:, 52] = np.log1p(ib); R[:, 53] = np.log1p(ia)
    R[:, 54] = (E[:, 4] - E[:, 5]) / (E[:, 4] + E[:, 5] + 1.0); R[:, 55] = np.log1p(E[:, 2] + E[:, 3]); R[:, 56] = np.log1p(E[:, 4] + E[:, 5])
    R[:, 57] = R[:, 49] - R[:, 48]; R[:, 58] = R[:, 50] - R[:, 51]; R[:, 59] = (vb1[rows] - va1[rows]) / np.maximum(vb1[rows] + va1[rows], 1.0)
    R[:, 60:72] = G[ki]
    xr = x[rows]; LB0 = np.log1p(np.maximum(MR.dec_vol(xr[:, 22:33], r, 0)[:, 1:11], 0)); LA0 = np.log1p(np.maximum(MR.dec_vol(xr[:, 33:44], r, 1)[:, 1:11], 0)); LB1 = np.log1p(np.maximum(MR.dec_vol(xr[:, 74:85], r, 2)[:, 1:11], 0)); LA1 = np.log1p(np.maximum(MR.dec_vol(xr[:, 85:96], r, 3)[:, 1:11], 0))
    R[:, 72:152] = np.concatenate([LB0, LA0, LB1, LA1, LB0 - LA0, LB1 - LA1, LB1 - LB0, LA1 - LA0], 1)
    R[:, 41] = (ask[rows] - bid[rows]); R[:, 42] = (F[ki, 8] + 1.0) / (F[ki, 7] + F[ki, 8] + 2.0); R[:, 43] = (F[ki, 14] + 1.0) / (F[ki, 13] + F[ki, 14] + 2.0)
    # next quote move seen from each scored row (NOT a feature: for sanity checks against the labels)
    nxt = np.zeros(len(rows), np.int8); kk = ki + 1; ok = kk < K
    mm = (bid + ask)[st]; nxt[ok] = np.sign(mm[kk[ok]] - mm[ki[ok]])
    return s, (rows.astype(np.int32), R, nxt), (okp.mean(), par, agree, cover, K, nfall), stays
if __name__ == '__main__':
    from multiprocessing import Pool
    seqs = np.flatnonzero(RV == REG); t = time.time(); os.makedirs('/dev/shm/lvl', exist_ok=True)
    if '--n' in sys.argv: seqs = seqs[:int(sys.argv[sys.argv.index('--n') + 1])]
    with Pool(NP) as p: res = p.map(work, [int(s) for s in seqs], chunksize=2)
    st = np.array([r[2] for r in res]); print(f'r{REG}: {len(seqs)} seq in {time.time() - t:.0f}s; decode integer {st[:, 0].mean():.4f} (min {st[:, 0].min():.4f}); spread identity {st[:, 1].mean():.4f} (min {st[:, 1].min():.4f}, seq below .999: {(st[:, 1] < .999).sum()}); fallback rows/seq {st[:, 5].mean():.1f}; quote changes on a6 rows {st[:, 2].mean():.4f}; a6 rows that are quote changes {st[:, 3].mean():.4f}; stays/seq median {np.median(st[:, 4]):.0f} (10%-90%: {np.percentile(st[:, 4], 10):.0f}-{np.percentile(st[:, 4], 90):.0f})', flush=True)
    np.savez('/dev/shm/lvl/r%d_stays%s.npz' % (REG, '_n' if '--n' in sys.argv else ''), seq=np.concatenate([np.full(len(r[3][0]), r[0], np.int32) for r in res]), row=np.concatenate([r[3][0] for r in res]), F=np.concatenate([r[3][1] for r in res]), dnx=np.concatenate([r[3][2] for r in res]), SV=np.concatenate([r[3][3] for r in res]), names=np.array(FN[:35]))
    res = [r for r in res if r[1] is not None]
    SQ = np.concatenate([np.full(len(r[1][0]), r[0], np.int32) for r in res]); RW = np.concatenate([r[1][0] for r in res]); F = np.concatenate([r[1][1] for r in res]); NX = np.concatenate([r[1][2] for r in res])
    Y = np.load(D + 'valid_y.npy', mmap_mode='r'); y = np.concatenate([np.asarray(Y[r[0]])[r[1][0]] for r in res]).astype(np.float32)
    np.savez('/dev/shm/lvl/r%d%s.npz' % (REG, '_n' if '--n' in sys.argv else ''), seq=SQ, row=RW, F=F, nxt=NX, y=y, names=np.array(FN)); print('rows', len(SQ), 'saved', flush=True)
    d = y[:, 0] - y[:, 1]; w = np.abs(np.clip(y, -2, 2)).sum(1); ok = NX != 0
    print(f'sanity: sign(t0 - t1) == direction of the next quote move on {(np.sign(d[ok]) == NX[ok]).mean():.4f} of scored rows, weighted {((np.sign(d[ok]) == NX[ok]) * w[ok]).sum() / w[ok].sum():.4f}')
