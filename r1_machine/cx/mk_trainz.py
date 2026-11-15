import re
s = open('/workspace/cx/agy_exp/train_wlob5.py').read()
a = "        um_var=a.um_var, odrop=a.odrop, hz=a.hz\n    ).to(dev)\n"
assert s.count(a) == 1
b = a + "    if os.environ.get('WL_W15'):      # fb 11-13: override of the y/z readout mix used by the losses and by the KD (0 = z readout only)\n        with torch.no_grad(): model.w15.copy_(torch.tensor([float(v) for v in os.environ['WL_W15'].split(',')], dtype=torch.float32, device=dev))\n        print('w15 override', model.w15.tolist(), flush=True)\n"
s = s.replace(a, b)
assert 'import os' in s or re.search(r'^import .*\bos\b', s, re.M), 'os not imported'
open('/workspace/cx/agy_exp/train_wlob5z.py', 'w').write(s); print('written')
