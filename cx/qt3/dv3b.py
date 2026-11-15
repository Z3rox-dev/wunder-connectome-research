"""Per-chain test of the integer ladder hypothesis v_i = v0 + i (first M states): single regime, single family, each side separately."""
import numpy as np, sys, pickle
np.set_printoptions(linewidth=250, precision=5, suppress=True)
S = pickle.load(open('/workspace/cx/qt3/dv_stage1.pkl', 'rb')); PAT = np.array([(-1, -1, -1, -1), (1, 1, -1, 1), (1, 1, -1, -1), (-1, 1, 1, 1)]); M = int(sys.argv[1]) if len(sys.argv) > 1 else 40
def test(C, v, cols, side, elo, ehi):
    rows = []
    for j in cols:
        P = C[:, j]; k = np.clip(np.floor(P), 0, 98).astype(int); f = P - k
        for n in range(len(C)):
            row = np.zeros(100 + 4); 
            for kk, wt in ((k[n], 1 - f[n]), (k[n] + 1, f[n])):
                if (side == 0 and kk < elo) or (side == 1 and kk > ehi): row[kk] += wt
            row[100 + j] = -v[n]; rows.append(row)
    A = np.array(rows); used = np.abs(A).sum(0) > 0; sv = np.linalg.svd(A[:, used], compute_uv=False); return sv[-1] / sv[-2], used.sum(), len(rows)
for r in range(4):
    d = S[r]
    for f, (s, rep, C, wc) in enumerate(d['fams']):
        C = C[:M]; txt = []
        for side in (0, 1):
            cols = [j for j in range(4) if (PAT[s, j] > 0) == (side == 1)]
            if not cols: continue
            for v0 in (1, 2, 3):
                q, nu, ne = test(C, v0 + np.arange(len(C)), cols, side, d['elo'], d['ehi']); txt.append(f'{"lo" if side == 0 else "hi"} v0={v0}: {q:.1e} ({ne}eq/{nu}unk)')
        print(f'r{r} fam {f} pattern {tuple(PAT[s])} chain {rep} first {C[0].round(2)} w0 {wc[0]} | ' + ' | '.join(txt))
