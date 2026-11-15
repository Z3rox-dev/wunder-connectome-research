"""RUN vs TOUCH at large-tick i0 quote changes (all valid large-tick seqs; train-only T12H pair = out-of-sample model).
Outcome of event e: label at row e-1 in ticks: run = max(|t0|,|t1|) >= 2, touch = <= 1. Direction (diagnostic alignment only) = sign(t0-t1) at e-1.
Indicators at row e-L (L = 1..100): model magnitude |p0-p1| and max|p|, decoded i0 queues aligned to the side being depleted (UP -> ask) and the
other side, raw i0 volume blocks aligned, activity (quote changes in last 200 / 1000 rows), leak-free past streak (feature-decoded past directions),
timers a5/a6/a7/a0, slow activity a2/a3, i1 activity. Saves AUC-by-lag arrays + decile tables to plots/png/run_touch.npz."""
import numpy as np, sys, torch
sys.path.insert(0, '/workspace/cx'); from common import *
from sklearn.metrics import roc_auc_score
VX, _ = load('valid'); VY = np.load(D + 'valid_y.npy', mmap_mode='r'); lt = np.load(D + 'lt_cluster_valid.npy')
P = (np.load('/dev/shm/q_T12H_s96.npz')['v'].astype(np.float32) + np.load('/dev/shm/q_T12H_s197.npz')['v'].astype(np.float32)) / 2
um = Unmix([f'/workspace/cx/runs/pnl_{a}_{b}.pt' for a, b in ((22, 33), (33, 44), (74, 85), (85, 96))])
cf = np.load('/workspace/cx/plots/png/event_dir_coef.npy'); Wc, bc = cf[:-1], cf[-1]
LAGS = np.array([1, 2, 3, 5, 8, 12, 20, 30, 50, 75, 100])
NAMES = ['model |p0-p1|', 'model max|p|'] + [f'dep side comp{c}' for c in range(11)] + [f'opp side comp{c}' for c in range(11)] + \
        ['raw vol dep side mean', 'raw vol opp side mean', 'quote changes last 200', 'quote changes last 1000', 'past same-dir streak', 'past streak share 20',
         'a5 since trade', 'a6 since quote chg', 'a7 since i1 evt', 'a0 log dt', 'a2 slow act', 'a3 slow act', 'i1 rows changed last 50']
rec = [[] for _ in NAMES]; lab = []; grp = []
for i in np.where(lt >= 0)[0]:
    x = np.asarray(VX[i], np.float32); y = np.asarray(VY[i], np.float32)
    ch = np.where(x[:, 110] < -5)[0]; ch = ch[ch >= 2]
    if len(ch) < 30: continue
    yt = np.round(y / 0.657); ev = ch[(ch >= 1200) & (ch < L - 1)]
    if not len(ev): continue
    with torch.no_grad(): xt = torch.from_numpy(x)[None]; u = um(xt, xt[:, 0]).numpy()[0]
    sb, sa = u[:, 0:11], u[:, 44:55]
    edir = np.sign(np.c_[x[ch, 0:44] - x[ch - 1, 0:44], x[ch, 0:44], x[ch - 1, 0:44]] @ Wc + bc)
    # leak-free past streak: number of consecutive same-direction past events (within 100 rows of each other) ending at the last past event
    streak = np.ones(len(ch))
    for k in range(1, len(ch)):
        if edir[k] == edir[k - 1] and ch[k] - ch[k - 1] <= 100: streak[k] = streak[k - 1] + 1
    sshare = np.array([(streak[max(0, k - 19):k + 1] >= 2).mean() for k in range(len(ch))])
    idx = np.arange(L); jj = np.searchsorted(ch, idx, side='right') - 1                 # index of last past event at each row
    stk_row = np.where(jj >= 0, streak[np.maximum(jj, 0)], 0); ssh_row = np.where(jj >= 0, sshare[np.maximum(jj, 0)], 0)
    cnt = lambda w: np.searchsorted(ch, idx, side='right') - np.searchsorted(ch, idx - w, side='right')
    i1c = np.r_[0, (np.abs(np.diff(x[:, 52:104], axis=0)) > 1e-6).any(1)].astype(np.float32); i1c50 = np.convolve(i1c, np.ones(50), 'full')[:L]
    c200, c1000 = cnt(200), cnt(1000); pm = np.abs(P[i][:, 0] - P[i][:, 1]); px = np.abs(P[i]).max(1)
    for e in ev:
        t = yt[e - 1]; d = np.sign(t[0] - t[1])
        if d == 0: continue
        run = np.abs(t).max() >= 2; dep, opp = (sa, sb) if d > 0 else (sb, sa); rdep, ropp = (x[:, 33:44], x[:, 22:33]) if d > 0 else (x[:, 22:33], x[:, 33:44])
        r = e - LAGS
        vals = [pm[r], px[r]] + [dep[r, c] for c in range(11)] + [opp[r, c] for c in range(11)] + [rdep[r].mean(1), ropp[r].mean(1), c200[r], c1000[r], stk_row[r], ssh_row[r],
                x[r, 109], x[r, 110], x[r, 111], x[r, 104], x[r, 106], x[r, 107], i1c50[r]]
        for k, v in enumerate(vals): rec[k].append(v)
        lab.append(run); grp.append(lt[i] == 1)
lab = np.array(lab); grp = np.array(grp); print('events', len(lab), 'run share', lab.mean().round(3), '| in sub-market B', grp.mean().round(3))
AUC = {}
for k, n in enumerate(NAMES):
    M = np.array(rec[k], np.float32); a = np.array([roc_auc_score(lab, M[:, j]) for j in range(len(LAGS))]); AUC[n] = a
order = sorted(NAMES, key=lambda n: -abs(AUC[n][2] - 0.5))
for n in order: print(f'  {n:26s} ' + ' '.join(f'L{l}:{a:.3f}' for l, a in zip(LAGS, AUC[n])))
dec = {}
for n in order[:8]:
    v = np.array(rec[NAMES.index(n)], np.float32)[:, 2]; q = np.quantile(v, np.linspace(0, 1, 11)); b = np.clip(np.searchsorted(q, v, side='right') - 1, 0, 9)
    dec[n] = np.array([lab[b == j].mean() for j in range(10)])
np.savez('/workspace/cx/plots/png/run_touch.npz', LAGS=LAGS, lab=lab, grp=grp, **{f'auc|{n}': AUC[n] for n in NAMES}, **{f'dec|{n}': dec[n] for n in dec},
         **{f'v3|{n}': np.array(rec[NAMES.index(n)], np.float32)[:, 2] for n in NAMES})
print('saved')
