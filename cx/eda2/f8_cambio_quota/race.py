"""Queue race and hazard (descriptive), per regime, scored rows: P(next move up | queue size quintiles), P(event within 20 rows | age, min queue), and
how the dedicated direction signal decays with distance."""
import numpy as np, sys
sys.path.insert(0, '.'); from build import RN
R = np.load('rows.npy', mmap_mode='r'); c = {n: np.asarray(R[:, k]) for k, n in enumerate(RN)}
dn = np.sign(c['nb'] + c['na'])
for g in (3, 0):
    s = (c['reg'] == g) & (dn != 0) & (c['sp'] == 1)
    qb, qa = c['qb'][s], c['qa'][s]; up = dn[s] > 0; tn = c['tonext'][s]; ag = c['age'][s]
    eb = np.quantile(qb, [.2, .4, .6, .8]); ea = np.quantile(qa, [.2, .4, .6, .8])
    ib = np.searchsorted(eb, qb); ia = np.searchsorted(ea, qa)
    print(f'\nregime {g}, spread 1: P(next move UP) by bid-queue quintile (rows, small->large) x ask-queue quintile (cols)')
    for i in range(5): print('   ', ' '.join(f'{up[(ib == i) & (ia == j)].mean():.2f}' for j in range(5)))
    print('  median rows to next change, same grid:')
    for i in range(5): print('   ', ' '.join(f'{np.median(tn[(ib == i) & (ia == j)]):5.0f}' for j in range(5)))
    mq = np.minimum(ib, ia)
    print('  P(change within 20 rows) by age bucket (rows) x min-queue quintile:')
    for lo, hi in ((0, 5), (5, 20), (20, 100), (100, 500), (500, 1e9)):
        b = (ag >= lo) & (ag < hi); print(f'    age {lo}-{hi}: ' + ' '.join(f'{(tn[b & (mq == j)] <= 20).mean():.2f}' for j in range(5)), f' (share {b.mean():.2f})')
