import numpy as np; from lib import *
t = load(); n = len(t['y0'])
print('rows', n, 'global', round(score(t), 4), 'halfA', round(score(t, pk=('a0', 'a1')), 4), 'halfB', round(score(t, pk=('b0', 'b1')), 4))
reg = t['reg'].astype(int); clu = t['clu'].astype(int); typ = t['typ'].astype(int)
cell = np.where(reg < 3, reg, 3 + np.maximum(clu, 0))  # 0..2 small, 3..5 c0..c2
CN = ['t.125', 't.241', 't.469', 'G c0', 'G c1', 'G c2']
TN = ['tocco su', 'tocco giu', 'tocco fermo', 'corsa su', 'corsa giu']
def show(title, segs, names):
    d = decomp(t, segs); print(f'\n== {title}  (peso% | contributo a rho | corr interna | +.05 interna -> globale | quota varianza non spiegata%)')
    for i in sorted(d, key=lambda i: -d[i][3]):
        v = d[i]; print(f'  {names(i):34s} {100*v[0]:6.2f} | {v[1]:.4f} | {v[2]:.3f} | +{v[3]:.4f} | {100*v[4]:5.1f}')
show('cella', cell, lambda i: CN[i])
show('cella x tipo', cell * 10 + typ, lambda i: f'{CN[i//10]} {TN[i%10]}')
age = t['age']; ab = np.digitize(age, [1, 2, 5, 20, 100, 500, 2000])
AN = ['0', '1', '2-4', '5-19', '20-99', '100-499', '500-1999', '2000+']
show('cella x eta dal cambio quota', cell * 10 + ab, lambda i: f'{CN[i//10]} eta {AN[i%10]}')
k = np.minimum(t['k'], 6).astype(int)
show('cella x k (0=tocco)', cell * 10 + k, lambda i: f'{CN[i//10]} k {i%10}')
sp = np.minimum(t['sp'], 4).astype(int)
show('cella x spread', cell * 10 + sp, lambda i: f'{CN[i//10]} spread {i%10}')
ep = np.where(typ >= 3, 1 + np.digitize(t['epos'], [1/3, 2/3]), 0)
show('cella x posizione nell episodio (corse)', cell * 10 + ep, lambda i: f'{CN[i//10]} ' + ['tocco', 'corsa inizio', 'corsa meta', 'corsa fine'][i%10])
pmb = np.digitize(t['pm'], [.05, .15, .3, .5])
show('cella x prob. maschera', cell * 10 + pmb, lambda i: f'{CN[i//10]} pm ' + ['<.05', '.05-.15', '.15-.3', '.3-.5', '>.5'][i%10])
