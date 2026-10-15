"""One readable chart: two book numbers of i0 (input) and target t0 (what to predict) over 600 steps."""
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
g, z0, zl = 0, 10000, 600
D = '/workspace/cx/data/'
x = np.asarray(np.load(D + 'train_x.npy', mmap_mode='r')[g, z0:z0 + zl], dtype=np.float32)
y = np.asarray(np.load(D + 'train_y.npy', mmap_mode='r')[g, z0:z0 + zl])
t = np.arange(z0, z0 + zl)
SURF, INK, INK2, GRID, BLUE, ORANGE = '#fcfcfb', '#0b0b0b', '#52514e', '#e4e3df', '#2a78d6', '#eb6834'
plt.rcParams.update({'figure.facecolor': SURF, 'axes.facecolor': SURF, 'savefig.facecolor': SURF, 'font.size': 11,
                     'axes.edgecolor': GRID, 'axes.labelcolor': INK2, 'text.color': INK, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8,
                     'axes.titlesize': 12, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left'})
fig, (a, b) = plt.subplots(2, 1, figsize=(13, 8.2), sharex=True, gridspec_kw={'height_ratios': [1.25, 1]})
note = dict(fontsize=10, color=INK, arrowprops=dict(arrowstyle='-', color=INK2, lw=0.9), ha='center')

bid, ask = x[:, 0], x[:, 16]
a.plot(t, ask, color=ORANGE, lw=1.8, drawstyle='steps-post'); a.plot(t, bid, color=BLUE, lw=1.8, drawstyle='steps-post')
a.annotate('i0_p16  (una colonna "ask")', (t[-1], ask[-1]), xytext=(6, 0), textcoords='offset points', va='center', fontsize=10)
a.annotate('i0_p0  (una colonna "bid")', (t[-1], bid[-1]), xytext=(6, 0), textcoords='offset points', va='center', fontsize=10)
ch = np.flatnonzero(np.diff(bid) != 0); runs = np.diff(np.r_[0, ch, zl - 1]); k = runs.argmax(); s = np.r_[0, ch][k]
a.annotate('linea piatta: il book di i0\nnon sta cambiando', (t[s + runs[k] // 2], bid[s + 1]), xytext=(0, 38), textcoords='offset points', **note)
j = np.abs(np.diff(bid)).argmax()
a.annotate('gradino: il book è cambiato\n(ordini aggiunti, tolti o eseguiti)', (t[j + 1], (bid[j] + bid[j + 1]) / 2), xytext=(70, 95), textcoords='offset points', **note)
a.set_ylim(-2.6, 2.6); a.set_xlim(z0, z0 + zl + 105)
a.set_title('INPUT  ·  2 dei 112 numeri che il modello riceve a ogni step')
a.set_ylabel('valore (scala anonima,\nnon è un prezzo)')

t0 = y[:, 0]
b.axhline(0, color=INK2, lw=0.9)
b.fill_between(t, 0, t0, step='post', color=BLUE, alpha=0.15, lw=0)
b.plot(t, t0, color=BLUE, lw=1.8, drawstyle='steps-post')
m = np.abs(t0).argmax()
b.annotate('lontano da zero: dopo questo momento\nil prezzo di i0 si muove molto', (t[m] + 40, t0[m]), xytext=(210, -40), textcoords='offset points', **note)
z = np.flatnonzero(np.abs(t0) < 0.15); z = z[z > zl * 0.5]
if len(z): b.annotate('vicino a zero: dopo, il prezzo\nresta quasi fermo', (t[z[len(z) // 2]], t0[z[len(z) // 2]]), xytext=(0, 60), textcoords='offset points', **note)
b.annotate('t0', (t[-1], t0[-1]), xytext=(6, 0), textcoords='offset points', va='center', fontsize=10)
b.set_title('DA PREVEDERE  ·  target t0: quanto si muoverà il prezzo di i0 nel futuro')
b.set_ylabel('target t0'); b.set_xlabel('step (ogni step è un istante; qui 600 dei 20.000 di una sequenza)')
fig.suptitle('Cosa c\'è nei dati: sopra quello che il modello vede, sotto quello che deve indovinare', x=0.012, ha='left', fontsize=14, fontweight='bold')
fig.tight_layout(rect=(0, 0, 1, 0.96)); fig.savefig('/workspace/cx/plots/grafico_semplice.png', dpi=130)
