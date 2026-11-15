"""Analysis 1 (honest, V2 never seen by any of these students):
 (a) lineage table by regime / cell, prediction correlations, lineage mixes
 (b) student vs its own teacher (TQU) by age cell
 (c) age-conditional causal smoothing inside a quiet stretch
 (d) bootstrap noise of paired differences for samples of the public-test size"""
import numpy as np, sys, os, itertools
sys.path.insert(0, '/workspace/cx')
import fbeval as E
from fbeval import *
np.set_printoptions(linewidth=200, precision=4, suppress=True)
have = lambda n: os.path.exists(PRED + n + '.npy')
G = {'OLDA': [n for n in ('STQU_s96', 'STQU_s197', 'STQU_s300') if have(n)], 'OLDB': [n for n in ('STB_s96', 'STB_s197') if have(n)], 'Q0': [n for n in ('STQ0_s96', 'STQ0_s197', 'STQ0_s300', 'STQ0_s400') if have(n)],
     'W2R': [n for n in ('STW2R_s96', 'STW2R_s197') if have(n)], 'W2C': [n for n in ('STW2C_s96',) if have(n)], 'W3T': [n for n in ('STW3T_s96', 'STW3T_s197') if have(n)], 'W3Q': [n for n in ('STW3Q_s96',) if have(n)]}
G = {k: v for k, v in G.items() if v}
PR = {k: ens(v) for k, v in G.items()}
print('groups', {k: len(v) for k, v in G.items()})
# teacher TQU on valid (honest on V2)
TQ = np.load('/dev/shm/tch/valid_tchTQU.npy', mmap_mode='r'); PR_T = np.asarray(TQ[:], np.float32)
rows = {k: table(p) for k, p in PR.items()}; rows['TQU(teacher)'] = table(PR_T)
print('\n== (a) lineage ensembles on V2'); show(rows)
for r in range(4): print(f'\n-- r{r} by rows since last quote change'); show(rows, keys=agekeys(r))
# single members
print('\n== single students'); show({n: table(P(n), extra=False) for v in G.values() for n in v}, keys=('ALL', 'r0', 'r1', 'r2', 'r3'))
# correlations of predictions on evaluated rows of V2 per regime
y = Y()[V2]; m = M()[V2]; rv = RV[V2]; names = list(PR)
for r in range(4):
    s = rv == r; mm = m[s] > 0; C = np.zeros((len(names), len(names)))
    Z = [np.clip(PR[n][V2][s][mm].astype(np.float64), -2, 2) for n in names]
    for i in range(len(names)):
        for j in range(len(names)):
            C[i, j] = np.mean([np.corrcoef(Z[i][:, k], Z[j][:, k])[0, 1] for k in (0, 1)])
    print(f'\n-- r{r} prediction correlation (evaluated rows)', names); print(C)
# lineage mixes per regime
print('\n== mixes per regime (V2): score of w*A + (1-w)*B on that regime')
def reg_score(p, r): s = rv == r; return wc(p[V2][s] if p.shape[0] == N else p[s], y[s], m[s])
for a_, b_ in itertools.combinations(names, 2):
    line = f'{a_}+{b_}: '
    for r in range(4):
        best = max(((reg_score(w * PR[a_] + (1 - w) * PR[b_], r), w) for w in (0, .25, .5, .75, 1)))
        s0 = reg_score(PR[a_], r); s1 = reg_score(PR[b_], r); line += f' r{r} A {s0:.4f} B {s1:.4f} 50/50 {reg_score(.5 * PR[a_] + .5 * PR[b_], r):.4f} best {best[0]:.4f}@{best[1]:.2f} |'
    print(line)
# (b) student vs teacher by age cell: same teacher TQU -> OLDA, OLDB, W2C, W3T
print('\n== (b) student minus teacher(TQU) by age cell, x1e4')
for r in range(4):
    show({'TQU(teacher)': rows['TQU(teacher)'], **{k: rows[k] for k in ('OLDA', 'OLDB', 'W2C', 'W3T', 'W3Q') if k in rows}}, keys=agekeys(r), base='TQU(teacher)')
np.save('/dev/shm/pred/_rows_an1.npy', np.array([rows], dtype=object), allow_pickle=True)
