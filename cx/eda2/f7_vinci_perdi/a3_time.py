import numpy as np; from lib import *
from sklearn.metrics import roc_auc_score
t = load(); reg = t['reg'].astype(int); typ = t['typ'].astype(int); L = t['lags']; LP = t['lagp'].astype(np.float32)
CN = ['t.125', 't.241', 't.469', 'grande']
print('### corr(previsione alla riga t+d, etichetta alla riga t), metrica per regime')
print('   d   ' + ' '.join(f'{c:>8s}' for c in CN))
order = np.argsort(np.r_[L, 0]); Ls = np.r_[L, 0][order]
for d in Ls:
    vals = []
    for g in range(4):
        R = reg == g
        if d == 0: p0, p1 = t['p0'][R], t['p1'][R]
        else:
            j = int(np.flatnonzero(L == d)[0]); p0, p1 = LP[R, j, 0], LP[R, j, 1]
        vals.append(np.mean([wp(t['y0'][R], p0), wp(t['y1'][R], p1)]))
    print(f'  {d:+4d}  ' + ' '.join(f'{v:8.4f}' for v in vals))
print('\n### per righe alla distanza nxt dal PROSSIMO cambio quota (descrittivo) e eta dall ultimo')
nb = np.digitize(t['nxt'], [1, 2, 5, 20, 100]); NN = ['0', '1', '2-4', '5-19', '20-99', '100+']
for g in range(4):
    R = reg == g; s = []
    for i in range(6):
        k = R & (nb == i)
        if k.sum() > 1000: s.append(f'{NN[i]}: {score(t, k):.3f} ({100*np.abs(t["y0"][k]).sum()/np.abs(t["y0"][R]).sum():.0f}%)')
    print(f'  {CN[g]:7s} ' + ' | '.join(s))
print('\n### corse: accuratezza di direzione per righe dall inizio dell episodio di corsa')
isrun = np.isin(typ, [3, 4]); side = np.where(typ == 3, 1, np.where(typ == 4, -1, 0)); D = t['p0'] - t['p1']
eb = np.digitize(t['esince'], [1, 5, 20, 100, 500, 2000]); EN = ['0', '1-4', '5-19', '20-99', '100-499', '500-1999', '2000+']
for g in range(4):
    R = (reg == g) & isrun; s = []
    for i in range(7):
        k = R & (eb == i)
        if k.sum() > 2000: s.append(f'{EN[i]}: {(np.sign(D[k]) == side[k]).mean():.2f}/{np.mean(D[k]*side[k]):+.2f}')
    print(f'  {CN[g]:7s} acc/D*lato  ' + ' | '.join(s))
print('\n### corse: direzione dell ULTIMO cambio di quota osservato rispetto al lato della corsa (concorde/opposto) -> accuratezza e quota peso')
for g in range(4):
    R = (reg == g) & isrun; s = []
    for nm, k in (('concorde', R & (t['lastdir'] == side)), ('opposto', R & (t['lastdir'] == -side)), ('nessuno', R & (t['lastdir'] == 0))):
        if k.sum() > 1000: s.append(f'{nm}: acc {(np.sign(D[k]) == side[k]).mean():.2f} peso {k.sum()/R.sum():.2f}')
    print(f'  {CN[g]:7s} ' + ' | '.join(s))
print('\n### corse: k grande vs piccolo e lunghezza episodio -> accuratezza di direzione')
for g in range(4):
    R = (reg == g) & isrun; s = []
    for lo, hi in ((1, 1), (2, 2), (3, 4), (5, 99)):
        k = R & (t['k'] >= lo) & (t['k'] <= hi)
        if k.sum() > 1000: s.append(f'k{lo}-{hi}: acc {(np.sign(D[k]) == side[k]).mean():.2f}')
    print(f'  {CN[g]:7s} ' + ' | '.join(s))
