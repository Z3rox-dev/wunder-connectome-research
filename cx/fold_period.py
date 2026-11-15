"""Fold the period embedding of a --period checkpoint into plain biases (flag fixed to CX_PERIOD, default 1 = recent period):
rnn.inp.bias += rnn.inp.weight @ pemb * flag, head.bias += phead * flag -> ordinary checkpoint (period 0) usable by every packer/kernel.
Checks the folded model against the original on a few valid sequences. usage: python fold_period.py runs/IN.pt runs/OUT.pt"""
import sys, os, numpy as np, torch
import common
from common import Net, load, predict
src, dst = sys.argv[1:3]; flag = common.PCONST
ck = torch.load(src, weights_only=False, map_location='cpu'); sd = dict(ck['sd']); cfg = dict(ck['cfg']); assert cfg.get('period'), 'not a --period model'
pemb, phead = sd.pop('pemb').float(), sd.pop('phead').float()
W = sd['rnn.inp.weight'].float(); sd['rnn.inp.bias'] = (sd['rnn.inp.bias'].float() + flag * (W @ pemb)).to(sd['rnn.inp.bias'].dtype)
sd['head.bias'] = (sd['head.bias'].float() + flag * phead).to(sd['head.bias'].dtype)
cfg['period'] = 0; out = dict(ck); out['sd'] = sd; out['cfg'] = cfg; out['folded_period'] = flag; torch.save(out, dst)
VX, VY = load('valid'); idx = np.arange(0, 1873, 300)
m0 = Net(ck['dscale'], **ck['cfg']).cuda(); m0.load_state_dict(ck['sd']); m1 = Net(out['dscale'], **cfg).cuda(); m1.load_state_dict(sd)
p0 = predict(m0, VX, idx); p1 = predict(m1, VX, idx); print(f'folded {src} -> {dst} (flag {flag}): max|diff| {np.abs(p0 - p1).max():.2e}', flush=True)
