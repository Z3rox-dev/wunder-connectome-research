import numpy as np; from lib import *
t = load(); reg = t['reg'].astype(int); typ = t['typ'].astype(int); seq = t['seq'].astype(int)
base = score(t); G = reg == 3
v1 = set(np.sort(np.random.RandomState(0).permutation(1873)[:936]).tolist()); isv1 = np.array([s in v1 for s in range(1873)])[seq]
def with_p(mask, P0, P1):
    tt = dict(t); tt['p0'] = np.where(mask, P0, t['p0']); tt['p1'] = np.where(mask, P1, t['p1']); return score(tt)
truedir = np.where(np.isin(typ, [0, 3]), 1, np.where(np.isin(typ, [1, 4]), -1, 0))
D = t['p0'] - t['p1']
for g, nm in ((3, 'tick grande'), (0, 't.125'), (1, 't.241'), (2, 't.469')):
    R = reg == g; known = R & (truedir != 0)
    wrong = known & (np.sign(D) != truedir)
    w = np.abs(np.clip(t['y0'], -2, 2)) + np.abs(np.clip(t['y1'], -2, 2))
    print(f'\n### {nm}: righe {R.sum()}  quota peso con segno sbagliato {w[wrong].sum()/w[known].sum():.3f} (righe {wrong.sum()/known.sum():.3f})')
    for tn, ti in (('tocchi', [0, 1]), ('corse', [3, 4])):
        kk = known & np.isin(typ, ti); print(f'   {tn}: segno sbagliato su peso {w[kk & wrong].sum()/w[kk].sum():.3f}')
    swap = wrong
    print(f'   oracolo SEGNO (scambia p0,p1 dove la direzione e sbagliata): globale {with_p(swap, t["p1"], t["p0"]) - base:+.4f}')
    perf = R
    print(f'   oracolo PERFETTO su tutta la cella: {with_p(perf, t["y0"], t["y1"]) - base:+.4f}')
    print(f'   oracolo PERFETTO solo righe segno giusto: {with_p(R & ~wrong, t["y0"], t["y1"]) - base:+.4f}; solo segno sbagliato: {with_p(wrong, t["y0"], t["y1"]) - base:+.4f}')
    # class oracle: tocco vs corsa known, direction from model: replace with class-conditional mean template (in ticks*unit) given model direction
    u = {0: .125, 1: .241, 2: .469, 3: .657}[g]
# confusion & calibration in tick grande: bins of model direction D, empirical class freqs (V1 fit) and readout
print('\n### tick grande: frequenze delle classi vere per fasce della previsione di direzione D=p0-p1 (unita)')
TN = ['tocco su', 'tocco giu', 'fermo', 'corsa su', 'corsa giu']
qs = np.quantile(D[G], np.linspace(0, 1, 11)); b = np.clip(np.digitize(D, qs[1:-1]), 0, 9)
w = np.abs(np.clip(t['y0'], -2, 2)) + np.abs(np.clip(t['y1'], -2, 2))
print('  fascia  D_medio | ' + ' | '.join(f'{x:>9s}' for x in TN) + ' |  E[k|corsa su] E[k|corsa giu]')
for i in range(10):
    k = G & (b == i); f = np.bincount(typ[k], minlength=5) / k.sum()
    ku = t['k'][k & (typ == 3)].mean(); kd = t['k'][k & (typ == 4)].mean()
    print(f'  {i:2d}   {D[k].mean():+.3f}  | ' + ' | '.join(f'{x:9.3f}' for x in f) + f' |  {ku:.2f}  {kd:.2f}')
# predicted class by argmax of V1 freq per bin -> confusion on V2
F = np.array([np.bincount(typ[G & (b == i) & isv1], minlength=5) for i in range(10)], float); F /= F.sum(1, keepdims=True)
pc = np.argmax(F[b], 1)
k = G & ~isv1
print('\n### confusione V2 (righe; riga = vera, colonna = classe piu probabile data D, stimata su V1)')
M = np.zeros((5, 5)); np.add.at(M, (typ[k], pc[k]), 1); print('            ' + ' '.join(f'{x:>10s}' for x in TN))
for i in range(5): print(f'  {TN[i]:10s}' + ' '.join(f'{x:10.0f}' for x in M[i]))
# activity signal A = p0+p1: does the model know run vs touch?
A = t['p0'] + t['p1']
isrun = np.isin(typ, [3, 4])
from sklearn.metrics import roc_auc_score
print(f'\n### tick grande: AUC corsa-vs-tocco con A=p0+p1: {roc_auc_score(isrun[G], A[G]):.3f}; con |D|: {roc_auc_score(isrun[G], np.abs(D[G])):.3f}; con max(p0,p1): {roc_auc_score(isrun[G], np.maximum(t["p0"], t["p1"])[G]):.3f}')
kn = G & (truedir != 0)
print(f'### tick grande: AUC direzione (su vs giu) con D: tutte {roc_auc_score(truedir[kn] > 0, D[kn]):.3f}; tocchi {roc_auc_score(truedir[kn & ~isrun] > 0, D[kn & ~isrun]):.3f}; corse {roc_auc_score(truedir[kn & isrun] > 0, D[kn & isrun]):.3f}')
for g in range(3):
    kn2 = (reg == g) & (truedir != 0)
    print(f'### reg {g}: AUC direzione con D: tutte {roc_auc_score(truedir[kn2] > 0, D[kn2]):.3f}; corse {roc_auc_score(truedir[kn2 & isrun] > 0, D[kn2 & isrun]):.3f}')
