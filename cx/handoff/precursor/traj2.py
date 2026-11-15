"""Event-level: how is the decisive event of a long wait (>=100 rows) prepared? Moved-side vs other-side best queue at offsets before the event,
and trade-depletion on each side in windows before the event. 'agree' = P(moved side has the smaller queue / larger trade depletion)."""
import sys, numpy as np, torch
sys.path.insert(0, '/workspace/cx'); sys.path.insert(0, '/workspace/cx/eda2/f5_regola')
from multiprocessing import Pool
from common import Unmix
from path import path, reg
torch.set_num_threads(1); um = None
OFF = [1, 2, 5, 10, 20, 50, 100]
def one(s):
    global um
    if um is None: um = Unmix([f'/workspace/cx/runs/pnl_{a}_{b}.pt' for a, b in ((22, 33), (33, 44), (74, 85), (85, 96))])
    x, yt, sp, ev, bid, ask = path(s)
    with torch.no_grad(): u = um(torch.from_numpy(x[None]), torch.from_numpy(x[None, 0])).numpy()[0]
    qb, qa = -u[:, 4], -u[:, 54]; ev[0] = False; e = np.flatnonzero(ev)
    dv = np.round(x[:, 48:52], 3); uq, inv, cnt = np.unique(dv, axis=0, return_inverse=True, return_counts=True); trd = (inv.ravel() != cnt.argmax()) | (x[:, 109] < -5)
    dqb = np.r_[0, np.diff(qb)]; dqa = np.r_[0, np.diff(qa)]; dqb[ev] = 0; dqa[ev] = 0
    tb = np.cumsum(np.minimum(dqb, 0) * trd); ta = np.cumsum(np.minimum(dqa, 0) * trd)
    out = []
    for a, b in zip(e[:-1], e[1:]):
        wait = b - a
        if wait < 20 or a < 200: continue
        db, da = bid[b] - bid[b - 1], ask[b] - ask[b - 1]; d = np.sign(db + da)
        if d == 0 or sp[b - 1] != 1: continue
        up = d > 0                                   # up: ask side consumed (moved side = ask)
        row = [wait, up]
        for o in OFF + [wait - 1]:                   # last entry = wait start (row after previous event)
            t = b - o
            if t <= a: row += [np.nan, np.nan]; continue
            qm, qo = (qa[t], qb[t]) if up else (qb[t], qa[t]); row += [qm - qo, 0]
        for wnd in (5, 20, 100):
            t0 = max(a, b - wnd); t1 = b - 1 if wnd < 100 else max(a, b - 20); dm, do = ((ta[t1] - ta[t0]), (tb[t1] - tb[t0])) if up else ((tb[t1] - tb[t0]), (ta[t1] - ta[t0]))
            row += [dm, do]
        row += [trd[b] or trd[b - 1]]
        out.append(row)
    return np.array(out, np.float64).reshape(-1, 2 + 2 * (len(OFF) + 1) + 6 + 1)
if __name__ == '__main__':
    ids = np.flatnonzero(reg == 3)
    with Pool(24) as p: A = np.concatenate(p.map(one, ids, chunksize=2))
    wait = A[:, 0]
    for lo, hi in ((20, 100), (100, 500), (500, 10 ** 9)):
        c = (wait >= lo) & (wait < hi); B = A[c]; print(f'\nwaits {lo}-{hi}: {c.sum()} events, P(up) {B[:, 1].mean():.3f}, trade-triggered {B[:, -1].mean():.3f}')
        s = '  P(moved side queue smaller) at offset:'
        for i, o in enumerate(OFF + ['start']):
            v = B[:, 2 + 2 * i]; ok = ~np.isnan(v); s += f' {o}:{(v[ok] < 0).mean():.3f}'
        print(s)
        s = '  trade-depletion moved > other, window:'
        for i, wnd in enumerate((5, 20, 100)):
            dm, do = B[:, 2 + 2 * (len(OFF) + 1) + 2 * i], B[:, 3 + 2 * (len(OFF) + 1) + 2 * i]; nz = (dm != 0) | (do != 0)
            s += f' {wnd if wnd<100 else "[-100,-20]"}: {(dm[nz] < do[nz]).mean():.3f} (any {nz.mean():.2f})'
        print(s)
