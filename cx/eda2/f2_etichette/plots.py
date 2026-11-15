import numpy as np, sys, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, '.')
from recon import recon, U
r = recon(3); b, a, P, m = r['b'], r['a'], r['P'], r['m']; lo, hi = 1300, 3600; t = np.arange(lo, hi)
fig, ax = plt.subplots(figsize=(12, 4.5))
ax.step(t, b[lo:hi], where='post', color='#2a6fdb', lw=1.2, label='bid (ricostruito, tick)')
ax.step(t, a[lo:hi], where='post', color='#d9534f', lw=1.2, label='ask (ricostruito, tick)')
ax.step(t, P[lo:hi], where='post', color='k', lw=2, alpha=.7, label='P implicito dalle etichette')
sc = t[m[lo:hi]]; ax.plot(sc, np.full(len(sc), b[lo:hi].min() - .6), '|', color='#5cb85c', ms=8, label='righe valutate')
ax.set_xlabel('riga'); ax.set_ylabel('prezzo (tick, relativo)'); ax.set_title('Tick grande, sequenza valid #3: P resta fermo mentre il libro oscilla attorno ad esso'); ax.legend(loc='upper left', fontsize=8)
plt.tight_layout(); plt.savefig('f2_timeline_P.png', dpi=110)
