"""Transfer-robustness judge (2026-11-05): score groups of TRAIN-ONLY checkpoints (never trained on the 400 'hold' seqs)
on hold (same period, predicted-mask weights) and on all valid (next period, exact mask). A component whose gain shrinks
from hold to valid transfers worse across periods. Usage: eval_hv.py NAME=ck1,ck2 NAME2=ck3,ck4 ..."""
import os, sys; os.environ['CX_FASTSCAN'] = '1'
sys.path.insert(0, '/workspace/cx')
import numpy as np, torch, common
from common import *
sp = splits(); TX, TY = load('train'); VX, VY = load('valid')
TPM = np.load(D + 'train_pm.npy', mmap_mode='r'); VM = np.load(D + 'valid_m.npy', mmap_mode='r')
UN = np.array([.125, .241, .469, .657])
S = {'hold': (TX, TY, np.asarray(sp['hold']), 'train'), 'valid': (VX, VY, np.arange(len(VX)), 'valid')}
def load_ck(p):
    ck = torch.load(p, weights_only=False); cfg = dict(ck['cfg']); sd = ck['sd']
    if 'm1' in sd: common.NB = sd['m1'].shape[1]
    m = Net(ck['dscale'], **cfg).cuda().eval(); m.load_state_dict(sd, strict=False); return m
cache = {}
for arg in sys.argv[1:]:
    name, cks = arg.split('='); cks = cks.split(',')
    for sname, (X, Y, idx, kind) in S.items():
        P = 0
        for c in cks:
            key = (c, sname)
            if key not in cache:
                with torch.no_grad(): cache[key] = predict(load_ck(c), X, idx)
            P = P + cache[key]
        P = P / len(cks); y = np.asarray(Y[idx], np.float32)
        M = np.asarray(TPM[idx], np.float32) if sname == 'hold' else np.asarray(VM[idx])
        R = np.argmin(np.abs(np.load(D + kind + '_unit.npy')[idx][:, None] - UN[None]), 1)
        s = score(y, P, M)[0]; sr = [score(y[R == k], P[R == k], M[R == k])[0] for k in range(4)]
        print('%-10s %-5s ALL %.5f  ' % (name, sname, s) + ' '.join('r%d %.5f' % (k, v) for k, v in enumerate(sr)), flush=True)
