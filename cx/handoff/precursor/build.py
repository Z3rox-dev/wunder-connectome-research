"""r3 (tick .657) row table for the precursor study: scored rows >= 99 of all valid r3 sequences.
Diagnostics (non-causal): rows to next i0 quote change, next-event transition/type, label ticks.
Causal precursors: queues & flow decomposition over the current wait, trades, i1 during wait, last-change configuration, timers."""
import sys, numpy as np, torch
from multiprocessing import Pool
sys.path.insert(0, '/workspace/cx'); sys.path.insert(0, '/workspace/cx/eda2/f5_regola')
from common import D, L, Unmix, splits
from path import path, reg, U, DW
torch.set_num_threads(1)
OUT = '/tmp/claude-0/-workspace/2873ed23-ad53-4fc5-ba56-4bb5d0505cc6/scratchpad/precursor/'
P8 = np.load('/tmp/claude-0/-workspace/2873ed23-ad53-4fc5-ba56-4bb5d0505cc6/scratchpad/fresh/ens8_valid.npy', mmap_mode='r')
M = np.load(D + 'valid_m.npy', mmap_mode='r')
sp_ = splits(); HALF = np.full(1873, -1, np.int8); HALF[sp_['v1']] = 0; HALF[sp_['v2']] = 1
um = None
def since_cum(v, last):           # sum of v over rows (last, t]  (last = index of the last event row <= t)
    c = np.cumsum(v, 0); return c - c[np.clip(last, 0, None)]
def lagd(v, k):                   # v[t] - v[t-k]
    o = np.zeros_like(v); o[k:] = v[k:] - v[:-k]; return o
def boxsum(v, k):
    c = np.cumsum(v, 0); o = c.copy(); o[k:] = c[k:] - c[:-k]; return o
COLS = None
def build(s):
    global um, COLS
    if um is None: um = Unmix([f'/workspace/cx/runs/pnl_{a}_{b}.pt' for a, b in ((22, 33), (33, 44), (74, 85), (85, 96))])
    x, yt, sp, ev, bid, ask = path(s)
    with torch.no_grad(): u = um(torch.from_numpy(x[None]), torch.from_numpy(x[None, 0])).numpy()[0]
    qb, qa = -u[:, 4].astype(np.float64), -u[:, 54].astype(np.float64)
    ev[0] = False; idx = np.arange(L)
    last = np.maximum.accumulate(np.where(ev, idx, -1)); age = np.where(last >= 0, idx - last, idx + 1).astype(np.float32)
    nxt = np.minimum.accumulate(np.where(ev, idx, 10 ** 9)[::-1])[::-1]; nxt2 = np.r_[nxt[1:], 10 ** 9]
    has = nxt2 < 10 ** 9; j = np.clip(nxt2, 0, L - 1)
    tonext = np.where(has, nxt2 - idx, 99999).astype(np.float32)
    nb = np.where(has, bid[j] - bid, 0); na = np.where(has, ask[j] - ask, 0)
    # trades: dv block non-default (mode vector) or a5 sentinel
    dv = np.round(x[:, 48:52], 3); uq, inv, cnt = np.unique(dv, axis=0, return_inverse=True, return_counts=True); inv = inv.ravel()
    trd = (inv != cnt.argmax()) | (x[:, 109] < -5)
    dp = np.round(x[:, 44:48], 3); pu, pinv, pc = np.unique(dp, axis=0, return_inverse=True, return_counts=True)
    dpc = (x[:, 44:48] - pu[pc.argmax()]) * trd[:, None]; dvc = (x[:, 48:52] - uq[cnt.argmax()]) * trd[:, None]
    # next-event type (oracle): trade at/just before the event row; moved side queue just before
    tre = np.where(has, trd[j] | trd[np.clip(j - 1, 0, None)], False)
    # flow decomposition of the best queues (row diffs; event rows excluded since the level itself changes)
    dqb = np.r_[0, np.diff(qb)]; dqa = np.r_[0, np.diff(qa)]; dqb[ev] = 0; dqa[ev] = 0
    addb, adda = np.maximum(dqb, 0), np.maximum(dqa, 0)
    canb, cana = np.minimum(dqb, 0) * ~trd, np.minimum(dqa, 0) * ~trd
    trb, tra = np.minimum(dqb, 0) * trd, np.minimum(dqa, 0) * trd
    lp = np.clip(last, 0, None)
    qb_ev, qa_ev = qb[lp], qa[lp]
    # last-change configuration
    lpm = np.clip(lp - 1, 0, None); lb = (bid[lp] - bid[lpm]) * (last > 0); la = (ask[lp] - ask[lpm]) * (last > 0)
    evi = np.flatnonzero(ev); k = np.searchsorted(evi, idx, 'right')            # k = number of events <= t
    prevwait = np.zeros(L, np.float32); okk = k >= 2; prevwait[okk] = evi[k[okk] - 1] - evi[k[okk] - 2]
    ltr = (last > 0) & (trd[lp] | trd[lpm])
    m2 = (bid + ask).astype(np.float64)
    mom = lambda n: np.where(k > n, m2 - m2[np.clip(evi[np.clip(k - n - 1, 0, None)] , 0, None)], 0)
    nev1000 = boxsum(ev.astype(np.float64), 1000)
    # i1: price-block events and decoded mid moves (i0 direction decoder applied to i1 block, same coding)
    i1e = np.r_[False, (x[1:, 52:74] != x[:-1, 52:74]).any(1)]
    di1 = np.zeros(L); e1 = np.flatnonzero(i1e); di1[e1] = np.c_[x[e1, 52:74] - x[e1 - 1, 52:74], np.ones(len(e1))] @ DW[reg[s], 1]
    di1 = np.round(2 * di1) / 2
    q1 = u[:, 88 + 4].astype(np.float64) * -1, u[:, 132 + 10].astype(np.float64) * -1   # i1 best queues by analogy (block 2 comp 4, block 3 comp 10)
    i1imb = q1[0] - q1[1]
    m = np.asarray(M[s]).astype(bool).copy(); m[:99] = False; r = np.flatnonzero(m)
    y = np.asarray(np.load(D + 'valid_y.npy', mmap_mode='r')[s], np.float32); p = np.asarray(P8[s], np.float32)
    F = dict(
        seq=np.full(L, s), row=idx, half=np.full(L, HALF[s]), y0=y[:, 0], y1=y[:, 1], p0=p[:, 0], p1=p[:, 1], yt0=yt[:, 0], yt1=yt[:, 1],
        tonext=tonext, nb=nb, na=na, nsp=np.where(has, sp[j], sp), tre=tre, qmv=np.where(nb < 0, qb[np.clip(j - 1, 0, None)], np.where(na > 0, qa[np.clip(j - 1, 0, None)], 0)),
        # ---- causal ----
        age=age, sp=sp, qb=qb, qa=qa, qimb=qb - qa, qb_ev=qb_ev, qa_ev=qa_ev, dqb_s=qb - qb_ev, dqa_s=qa - qa_ev,
        velb=(qb - qb_ev) / (age + 1), vela=(qa - qa_ev) / (age + 1),
        dqb16=lagd(qb, 16), dqa16=lagd(qa, 16), dqb64=lagd(qb, 64), dqa64=lagd(qa, 64),
        accb=lagd(qb, 16) / 16 - (qb - qb_ev) / (age + 1), acca=lagd(qa, 16) / 16 - (qa - qa_ev) / (age + 1),
        addb=since_cum(addb, last), adda=since_cum(adda, last), canb=since_cum(canb, last), cana=since_cum(cana, last), trb=since_cum(trb, last), tra=since_cum(tra, last),
        ntr_s=since_cum(trd.astype(np.float64), last), ntr64=boxsum(trd.astype(np.float64), 64),
        **{f'dps{i}': since_cum(dpc[:, i].astype(np.float64), last) for i in range(4)}, **{f'dvs{i}': since_cum(dvc[:, i].astype(np.float64), last) for i in range(4)},
        **{f'dp64_{i}': boxsum(dpc[:, i].astype(np.float64), 64) for i in range(4)},
        i1n_s=since_cum(i1e.astype(np.float64), last), i1m_s=since_cum(di1, last), i1m500=boxsum(di1, 500), i1imb=i1imb, di1imb_s=i1imb - i1imb[lp],
        lb=lb, la=la, prevwait=prevwait, ltr=ltr, mom3=mom(3), mom10=mom(10), mom30=mom(30), nev1000=nev1000,
        a0=x[:, 104], a2=x[:, 106], a3=x[:, 107], a4=x[:, 108], a5=x[:, 109], a6=x[:, 110], a7=x[:, 111])
    COLS = list(F)
    return np.stack([np.asarray(v, np.float32)[r] for v in F.values()], 1), COLS
if __name__ == '__main__':
    ids = np.flatnonzero((reg == 3) & (HALF >= 0))
    with Pool(28) as pool: out = pool.map(build, ids, chunksize=2)
    R = np.concatenate([o[0] for o in out]); np.save(OUT + 'r3rows.npy', R)
    open(OUT + 'cols.txt', 'w').write('\n'.join(out[0][1])); print(R.shape, len(out[0][1]))
