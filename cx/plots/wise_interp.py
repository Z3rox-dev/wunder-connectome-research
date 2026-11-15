"""WiSE-FT weight interpolation: theta(alpha) = (1-alpha) parent + alpha child, saved as runs/<OUT>_a<alpha*100>.pt (same cfg).
python plots/wise_interp.py PARENT CHILD OUT a1,a2,..."""
import torch, sys
P, C, O, al = sys.argv[1], sys.argv[2], sys.argv[3], [float(v) for v in sys.argv[4].split(',')]
cp = torch.load(f'/workspace/cx/runs/{P}.pt', weights_only=False); cc = torch.load(f'/workspace/cx/runs/{C}.pt', weights_only=False)
assert cp['cfg'] == cc['cfg'] and cp['sd'].keys() == cc['sd'].keys()
for a in al:
    o = dict(cc); o['sd'] = {k: ((1 - a) * cp['sd'][k].float() + a * cc['sd'][k].float()).to(cc['sd'][k].dtype) if cp['sd'][k].is_floating_point() else cc['sd'][k] for k in cc['sd']}
    torch.save(o, f'/workspace/cx/runs/{O}_a{int(round(a * 100))}.pt'); print('saved', f'{O}_a{int(round(a * 100))}')
