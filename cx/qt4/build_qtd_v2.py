"""Assemble runs/qtd_v2.pt from qt4/vrefit_out.npz, refitting regime 2 with the correct lot unit (0.021194 = 0.10597/5).
Keys as runs/qtd.pt (L (4,99) log-slopes IN LOT UNITS, A (4,11,11), med/iqr/dsc (4,4,11) in lots) + unit (4: lot size in the old scale), c0 (4: additive constant -> integer absolute levels),
report (integrality per regime x block, rows with / without extreme-bin columns).  runs/qtd.pt is NOT touched."""
import numpy as np, sys, torch, time
sys.argv = ['vr_lib']; exec(open('/workspace/cx/qt4/vr_lib.py').read())
o = np.load('/workspace/cx/qt4/vrefit_out.npz'); Q = o['Q'].copy(); C0 = o['C0'].copy(); A2[0] = o['A0'].copy(); A2[1] = o['A1'].copy(); UNIT = o['UNIT'].copy()
# r1 lower tail: round 0 replaced the original width 3523.99 lots by a meaningless scan optimum (integer share 0.4% either way) -> restore the original
w_old = 3523.99; Q[1] = Q[1] - Q[1][1] + w_old; Q[1][0] = 0.0; print('r1 bin0 width restored', Q[1][1] - Q[1][0])
R = 2; UNIT[R] = 0.10597 / 5
Q[R] = np.concatenate([[0], np.cumsum(np.exp(L[R]))]) / UNIT[R]
D2 = load(R, 30, 5); TR = {sd: trans(D2[sd]) for sd in (0, 1)}; print('r2 start body share', round(share_inc(Q[R], TR), 4), flush=True)
q = body_fit(Q[R], TR, (.2, .15, .1, .07, .05, .03, .02, .02), 'r2 body'); q = body_fit(q, TR, (.03, .02, .02), 'r2 body pass2')
print('r2 body share', round(share_inc(q, TR), 4), flush=True); q = tail_fit(q, D2, R); Q[R] = q
# fresh report + normalisation statistics (lots)
med = np.zeros((4, 4, 11)); iqr = np.ones((4, 4, 11)); dsc = np.ones((4, 4, 11)); OFF = np.zeros((4, 4, 11)); REP = {}
for r in range(4):
    F = load(r, 16, 99)
    for j, (lo, sd) in enumerate(BL):
        P = np.concatenate([F[sd][i] for i in range(len(F[sd])) if (i % 2) == (j // 2)])
        ext = ((P < 1) | (P > 98)).any(1); n0 = G(Q[r], P) @ A2[sd]; fr = n0[~ext] - np.floor(n0[~ext]); OFF[r, j] = -np.angle(np.exp(2j * np.pi * fr).mean(0)) / (2 * np.pi)   # per-source offset: integer levels
        n = n0 + OFF[r, j]; lv = np.abs(n - np.round(n)).max(1) < .02
        dn = np.diff(n, axis=0); ch = (np.abs(dn) > 1e-6).any(1); e2 = (ext[1:] | ext[:-1])[ch]; inc = np.abs(dn[ch] - np.round(dn[ch])).max(1) < .02
        REP[f'r{r}_b{j}'] = dict(inc_body=float(inc[~e2].mean()), inc_ext=float(inc[e2].mean()) if e2.any() else None, lev_body=float(lv[~ext].mean()), lev_ext=float(lv[ext].mean()) if ext.any() else None, ext_rows=float(ext.mean()))
        print(f'FRESH r{r} block {j}: ' + ', '.join(f'{k} {v:.4f}' if v is not None else f'{k} -' for k, v in REP[f"r{r}_b{j}"].items()), flush=True)
        n0 = G(Q[r], P) @ A2[sd]; med[r, j] = np.median(n0[::20], 0); iqr[r, j] = np.maximum(np.quantile(n0[::20], .75, 0) - np.quantile(n0[::20], .25, 0), 1e-9)
        Dd = dn[ch]; mx = np.abs(Dd).max(1, keepdims=True)
        for k in range(11): v = np.abs(Dd[:, k]); v = v[v > 0.05 * mx[:, 0]]; dsc[r, j, k] = np.median(v) if len(v) > 20 else np.median(mx)
dq = np.diff(Q, axis=1); assert (dq > 0).all(), ('non-positive slope', np.argwhere(dq <= 0)[:5])
Lnew = np.log(dq); A4 = np.stack([A2[0], A2[1], A2[0], A2[1]])
torch.save(dict(L=torch.tensor(Lnew), A=torch.tensor(A4), med=torch.tensor(med), iqr=torch.tensor(iqr), dsc=torch.tensor(dsc), unit=torch.tensor(UNIT), off=torch.tensor(OFF), report=REP,
                note='11-10 workspace-65: refit of the volume map; n = cum[L](p) @ A + off[r, block] is integer (lots; off per regime x block x source, the absolute zero of each source is NOT identified: only integrality); a scalar c0 (same for the 11 mixed columns) does not exist in [-3000, 3000]; tails of r0/r1 not integer-resolvable in float32 (bins ~1e6 lots wide)'), '/workspace/cx/runs/qtd_v2.pt')
print('saved runs/qtd_v2.pt')
