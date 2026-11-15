import sys, numpy as np
sys.path.insert(0, '/workspace/cx'); sys.path.insert(0, '/workspace/cx/eda2/f5_regola')
from path import path, reg
agree=[]; 
for s in np.flatnonzero(reg==3)[:60]:
    x, y, sp, ev, bid, ask = path(s); ev[0]=False
    dx = np.diff(x[:, 0:22], axis=0, prepend=x[:1, 0:22]); d = np.sign(np.sign(dx).sum(1))
    m2 = bid+ask; dm = np.sign(np.diff(m2, prepend=m2[0]))
    e = np.flatnonzero(ev & (dm != 0))
    agree.append(((d[e] == dm[e]).mean(), (d[e] == -dm[e]).mean(), (d[~ev] != 0).mean()))
a = np.array(agree); print('majority-sign decoder vs path on i0 events: agree %.3f, opposite %.3f, nonzero-off-event rate %.3f' % tuple(a.mean(0)))
