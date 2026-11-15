import numpy as np; from lib import *
t = load(); reg = t['reg'].astype(int); clu = t['clu'].astype(int)
cell = np.where(reg < 3, reg, 3 + np.maximum(clu, 0)); CN = ['t.125', 't.241', 't.469', 'G c0', 'G c1', 'G c2']
def seg_stats(k):
    r8 = score(t, k); ra = score(t, k, ('a0', 'a1')); rb = score(t, k, ('b0', 'b1'))
    rab = np.mean([wp(t[f'a{j}'][k], t[f'b{j}'][k]) for j in range(2)])
    cei = (ra + rb) / 2 / np.sqrt(rab); return r8, cei, rab
glob = seg_stats(np.ones(len(reg), bool)); print(f'globale: 8 membri {glob[0]:.4f}  tetto (inf membri) {glob[1]:.4f}  accordo metà {glob[2]:.4f}')
rows = []
def run(title, segs, names):
    d = decomp(t, segs)
    for i in d:
        k = segs == i
        if d[i][0] < .004: continue
        r8, cei, rab = seg_stats(k); gap = max(cei - r8, 0); rec = gap * d[i][3] / .05
        rows.append((rec, title, names(i), d[i][0], r8, cei, rab, d[i][3]))
ab = np.digitize(t['age'], [1, 2, 5, 20, 100, 500]); AN = ['0', '1', '2-4', '5-19', '20-99', '100-499', '500+']
run('eta', cell * 10 + ab, lambda i: f'{CN[i//10]} eta {AN[i%10]}')
sp = np.minimum(t['sp'], 3).astype(int); run('spread', cell * 10 + sp, lambda i: f'{CN[i//10]} spread {i%10}{"+" if i%10==3 else ""}')
pmb = np.digitize(t['pm'], [.05, .15, .3, .5]); run('maschera', cell * 10 + pmb, lambda i: f'{CN[i//10]} pm ' + ['<.05', '.05-.15', '.15-.3', '.3-.5', '>.5'][i%10])
a7 = np.digitize(t['a7'], np.quantile(t['a7'], [.25, .5, .75])); run('raffica a7', cell * 10 + a7, lambda i: f'{CN[i//10]} a7 quartile {i%10}')
nd = np.digitize(np.abs(t['ndir']), [2, 3, 5]); run('mosse concordi consecutive', cell * 10 + nd, lambda i: f'{CN[i//10]} mosse consecutive ' + ['1', '2', '3-4', '5+'][i%10])
nb = np.digitize(t['nxt'], [1, 5, 20, 100]); run('(futuro) righe al prossimo cambio', cell * 10 + nb, lambda i: f'{CN[i//10]} prossimo cambio tra ' + ['0', '1-4', '5-19', '20-99', '100+'][i%10])
rows.sort(key=lambda r: -r[0])
print('\nrecuperabile_globale = (tetto - modello) x sensibilità; colonne: peso% | corr 8 | tetto | accordo metà | sens(+.05)')
for r in rows[:30]: print(f'  {r[0]:+.5f}  [{r[1]}] {r[2]:38s} {100*r[3]:5.1f}% | {r[4]:.3f} | {r[5]:.3f} | {r[6]:.4f} | +{r[7]:.4f}')
