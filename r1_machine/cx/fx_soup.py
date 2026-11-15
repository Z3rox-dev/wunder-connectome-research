"""Weight average ("soup") of checkpoints fine-tuned from the same initial net.  usage: fx_soup.py OUT.pt IN1.pt IN2.pt [...]"""
import sys, torch
out, ins = sys.argv[1], sys.argv[2:]
cks = [torch.load(p, map_location='cpu', weights_only=False) for p in ins]
sd = {}
for k, v in cks[0]['sd'].items():
    if torch.is_floating_point(v): sd[k] = torch.stack([c['sd'][k].float() for c in cks]).mean(0).to(v.dtype)
    else:
        assert all(torch.equal(c['sd'][k], v) for c in cks), k; sd[k] = v.clone()
assert all(str(c['cfg']) == str(cks[0]['cfg']) for c in cks)
o = dict(cks[0]); o['sd'] = sd; torch.save(o, out)
d = max(float((cks[0]['sd'][k].float() - cks[1]['sd'][k].float()).abs().max()) for k in sd if torch.is_floating_point(sd[k]))
print('SOUP', out, len(ins), 'nets; max |w1 - w2| =', round(d, 4))
