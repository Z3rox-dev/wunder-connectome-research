"""Exact V2 unseen in-period judge for WorldLOBNet & standard Net checkpoints (matches handoff/nov10/eval_inp3.py).
Never writes to /tmp unless CX_SAVE_V2_DIR is explicitly provided.
"""
import os, sys
import numpy as np
import torch

sys.path.insert(0, '/workspace/cx')
os.chdir('/workspace/cx')
import common
from common import D, L, Net, load, splits, score, FASTSCAN
from agy_exp.models import WorldLOBNet
from agy_exp.models_v2 import WorldLOB2Net
from agy_exp.train_wlob import predict_wlob
from agy_exp.train_wlob2 import predict_wlob2

FASTSCAN[0] = True
Q = '/tmp/claude-0/-workspace/e286fa8a-4cbd-460c-96ef-38002a7b8a8c/scratchpad/w/q/'
VX, VY = load('valid')
sp = splits()
I2 = sp['v2']
VM = np.array(np.load(D + 'valid_m.npy', mmap_mode='r')[:])[I2]
yv = np.asarray(VY[I2])
TN = np.load(Q + 'tonext.npy')[I2] if os.path.exists(Q + 'tonext.npy') else None
U = np.load(D + 'valid_unit.npy')[I2]
rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
C = np.load(D + 'lt_cluster_valid.npy')[I2]


def find_ckpt(n):
    for d in ('runs', '/workspace/cx/agy_exp/runs', '/dev/shm/agy_r2'):
        p = os.path.join(d, f'{n}.pt')
        if os.path.exists(p):
            return p
    if os.path.exists(n):
        return n
    raise FileNotFoundError(n)


@torch.no_grad()
def get_pred(n):
    f = Q + f'v2_{n}.npz'
    if os.path.exists(f):
        return np.load(f)['v'].astype(np.float32)
    save_dir = os.environ.get('CX_SAVE_V2_DIR', '')
    if save_dir and os.path.exists(os.path.join(save_dir, f'v2_{n}.npz')):
        return np.load(os.path.join(save_dir, f'v2_{n}.npz'))['v'].astype(np.float32)

    p_ckpt = find_ckpt(n)
    ck = torch.load(p_ckpt, map_location='cpu', weights_only=False)
    cfg = dict(ck['cfg'])
    if cfg.get('arch') == 'wlob':
        cfg.pop('arch')
        m = WorldLOBNet(ck['dscale'], **cfg).cuda()
        m.load_state_dict(ck['sd'])
        v = predict_wlob(m, VX, I2, bs=16, dev='cuda', chunk=2500, amp=True)
    elif cfg.get('arch') == 'wlob2':
        cfg.pop('arch')
        m = WorldLOB2Net(ck['dscale'], **cfg).cuda()
        m.load_state_dict(ck['sd'])
        v = predict_wlob2(m, VX, I2, bs=16, dev='cuda', chunk=2500, amp=True)
    else:
        qtd_ = cfg.get('qtd', 0 if ('feat.um.W0' in ck['sd'] or cfg.get('unmix') != 1) else 1)
        m = Net(ck['dscale'], **{**cfg, 'qtd': qtd_}).cuda()
        m.load_state_dict(ck['sd'])
        m.eval()
        RALL = np.argmin(np.abs(np.load(D + 'valid_unit.npy')[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
        v = np.zeros((len(I2), L, 2), np.float32)
        for i in range(0, len(I2), 16):
            x = torch.from_numpy(np.asarray(VX[I2[i:i + 16]])).cuda().float()
            st = None
            ps = []
            if qtd_:
                m.feat.um.reg_r = torch.from_numpy(RALL[I2[i:i + 16]]).cuda()
            if getattr(m, 'tick', 0):
                m.tick_r = torch.from_numpy(RALL[I2[i:i + 16]]).cuda()
            for t in range(0, L, 5000):
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    o, st = Net.forward(m, x[:, t:t + 5000], st)
                ps.append(o.float()[..., :2])
            v[i:i + 16] = torch.cat(ps, 1).cpu().numpy()
    del m
    torch.cuda.empty_cache()
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        np.savez(os.path.join(save_dir, f'v2_{n}.npz'), v=v.astype(np.float16))
    return v


seqc = [('V2', rv >= 0)] + [(f'r{k}', rv == k) for k in range(4)] + [('r3noc1', (rv == 3) & (C != 1)), ('c0', (rv == 3) & (C == 0)), ('c1', (rv == 3) & (C == 1)), ('c2', (rv == 3) & (C == 2))]
rowc = [('r3<20', 3, lambda t: t < 20), ('r3>=20', 3, lambda t: t >= 20), ('sm<5', -1, lambda t: t < 5), ('sm>=20', -1, lambda t: t >= 20)] if TN is not None else []


def sc(v):
    out = [score(yv[s], v[s], VM[s])[0] for _, s in seqc]
    for _, g_, fn in rowc:
        s = (rv == 3) if g_ == 3 else (rv < 3)
        out.append(score(yv[s], v[s], VM[s] & fn(TN[s]))[0])
    return np.array(out)


def main():
    names = [n for n, _ in seqc] + [n for n, _, _ in rowc]
    ctl = [n for n in sys.argv[1].split(',') if n]
    new = [n for n in sys.argv[2].split(',') if n]
    print('                        ' + ' '.join(f'{n:>8s}' for n in names))
    PC = {n: get_pred(n) for n in ctl}
    SC = {n: sc(v) for n, v in PC.items()}
    for n in ctl:
        print(f'{n:<24s}' + ' '.join(f'{x:8.4f}' for x in SC[n]))
    cm = np.mean(list(SC.values()), 0)
    csd = np.std(list(SC.values()), 0, ddof=1) if len(SC) > 1 else np.zeros_like(cm)
    print(f'{"CTL mean":<24s}' + ' '.join(f'{x:8.4f}' for x in cm))
    print(f'{"CTL sd":<24s}' + ' '.join(f'{x:8.4f}' for x in csd))
    PN = {}
    for n in new:
        PN[n] = get_pred(n)
        s_ = sc(PN[n])
        print(f'{n:<24s}' + ' '.join(f'{x:8.4f}' for x in s_))
        print(f'{"   - CTL mean":<24s}' + ' '.join(f'{x:+8.4f}' for x in s_ - cm))
    far = sum(PC.values()) / len(PC)
    sf = sc(far)
    print(f'{"ENS CTL (FAR)":<24s}' + ' '.join(f'{x:8.4f}' for x in sf))
    if len(new) >= 1:
        en = sum(PN.values()) / len(PN)
        print(f'{"ENS NEW":<24s}' + ' '.join(f'{x:8.4f}' for x in sc(en)))
        print(f'{"ENS NEW - ENS CTL":<24s}' + ' '.join(f'{x:+8.4f}' for x in sc(en) - sf))
        if len(new) == len(ctl) and len(new) > 1:
            diffs = np.array([sc(PN[nn]) - sc(PC[cc]) for nn, cc in zip(new, ctl)])
            dm = diffs.mean(0)
            ds = diffs.std(0, ddof=1) / np.sqrt(len(new))
            print(f'{"PAIRED mean diff":<24s}' + ' '.join(f'{x:+8.4f}' for x in dm))
            print(f'{"PAIRED t-stat":<24s}' + ' '.join(f'{x:+8.1f}' for x in dm / np.maximum(ds, 1e-6)))
        print(f'{"(ENS CTL+ENS NEW)/2-CTL":<24s}' + ' '.join(f'{x:+8.4f}' for x in sc((far + en) / 2) - sf))


if __name__ == '__main__':
    main()
