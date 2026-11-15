"""Model soup: average the weights of several fine-tuned copies of the same model. usage: python soup.py <out_name> <ckpt> [<ckpt> ...]"""
import sys, torch
out, cks = sys.argv[1], sys.argv[2:]
C = [torch.load(c, weights_only=False, map_location='cpu') for c in cks]
sd = {k: (sum(c['sd'][k].double() for c in C) / len(C)).to(C[0]['sd'][k].dtype) if C[0]['sd'][k].is_floating_point() else C[0]['sd'][k] for k in C[0]['sd']}
ck = dict(C[0]); ck['sd'] = sd; torch.save(ck, f'runs/{out}.pt'); print('saved', out, len(C))
