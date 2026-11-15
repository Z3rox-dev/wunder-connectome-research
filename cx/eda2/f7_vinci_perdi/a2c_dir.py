"""Tick grande: where is DIRECTION lost? Direction AUC/accuracy of the model by observable conditions (and the future time to next event)."""
import numpy as np; from lib import *
from sklearn.metrics import roc_auc_score
t = load(); S = np.load('/workspace/cx/eda2/f4_prevedibilita/state_valid.npy', mmap_mode='r')
NAMES = ['reg', 'spread', 'lastdir', 'lastsp', 'mom10', 'age', 'bb', 'ba', 'bbdep', 'badep', 'ntr', 'ev200', 'i1act', 'y0', 'y1', 'w', 'seq', 'row']
st = {n: np.asarray(S[:, i]) for i, n in enumerate(NAMES)}
assert (st['seq'] == t['seq']).all() and (st['row'] == t['row']).all(), 'order mismatch'
reg = t['reg'].astype(int); typ = t['typ'].astype(int); clu = t['clu'].astype(int)
G = reg == 3; dirn = np.where(np.isin(typ, [0, 3]), 1, np.where(np.isin(typ, [1, 4]), -1, 0)); D = t['p0'] - t['p1']
w = np.abs(np.clip(t['y0'], -2, 2)) + np.abs(np.clip(t['y1'], -2, 2))
K = G & (dirn != 0)
imb = st['ba'] - st['bb']   # bb, ba = minus queue size -> imb>0 means bid queue bigger (up pressure)
def tab(title, var, edges, names):
    b = np.digitize(var, edges); print(f'\n== {title}: quota peso | AUC direzione | accuratezza pesata | AUC del solo squilibrio')
    for i in range(len(edges) + 1):
        k = K & (b == i)
        if k.sum() < 3000: continue
        yb = dirn[k] > 0
        print(f'  {names[i]:16s} {w[k].sum()/w[K].sum():.3f} | {roc_auc_score(yb, D[k], sample_weight=w[k]):.3f} | {np.average(np.sign(D[k]) == dirn[k], weights=w[k]):.3f} | {roc_auc_score(yb, imb[k], sample_weight=w[k]):.3f}')
print(f'tick grande complessivo: AUC modello {roc_auc_score(dirn[K] > 0, D[K], sample_weight=w[K]):.3f}, AUC squilibrio {roc_auc_score(dirn[K] > 0, imb[K], sample_weight=w[K]):.3f}')
q = np.quantile(np.abs(imb[K]), [.2, .4, .6, .8]); tab('|squilibrio code| (quintili)', np.abs(imb), q, ['q1 bilanciato', 'q2', 'q3', 'q4', 'q5 sbilanciato'])
tab('eta dal cambio quota', t['age'], [5, 20, 100, 500], ['0-4', '5-19', '20-99', '100-499', '500+'])
tab('(futuro) righe al prossimo cambio', t['nxt'], [5, 20, 100, 500], ['<5', '5-19', '20-99', '100-499', '500+'])
tab('sotto-mercato', clu, [.5, 1.5], ['c0', 'c1', 'c2'])
tab('attività i1 (50 righe)', st['i1act'], [.5, 3, 10], ['0', '1-3', '4-10', '>10'])
tab('cambi quota ultime 200 righe', st['ev200'], [3, 10, 30], ['0-2', '3-9', '10-29', '30+'])
tab('svuotamento coda dal cambio (bbdep-badep)', st['bbdep'] - st['badep'], np.quantile((st['bbdep'] - st['badep'])[K], [.1, .3, .7, .9]), ['q<.1', '.1-.3', '.3-.7', '.7-.9', '>.9'])
tab('tipo di riga (vero)', typ, [.5, 1.5, 2.5, 3.5], ['tocco su', 'tocco giu', 'fermo', 'corsa su', 'corsa giu'])
