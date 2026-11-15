"""Export one or more trained streaming models (LRU and/or GRU, categorical heads) as ONE single-row ONNX graph that averages
their predictions; package a submission (onnxruntime, one call per row).  usage: python export_combo_onnx.py <out_dir> <ckpt> [<ckpt> ...]"""
import sys, os, zipfile, numpy as np, torch, torch.nn as nn
sys.path.insert(0, '/workspace/cx')
from common import Net, NF
from export_lru_onnx import LRUStep, SOL


class GRUStep(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.register_buffer('dscale', m.feat.dscale.clone()); self.rnn = m.rnn; self.head = m.head
        self.register_buffer('m1', m.m1.clone()); self.register_buffer('m0', m.m0.clone())
        self.Lr = m.rnn.num_layers; self.H = m.rnn.hidden_size; self.C = m.m1.shape[1]; self.N = None
    def forward(self, x, prev, h):                      # h: (layers, 1, H)
        d = ((x - prev) * self.dscale).clamp(-5, 5)
        o, hn = self.rnn(torch.cat([x, d], -1)[:, None], h)
        pr = self.head(o[:, 0]).view(1, 2, self.C).softmax(-1)
        return (pr * self.m1).sum(-1) / ((pr * self.m0).sum(-1) + 1e-4), hn


class Combo(nn.Module):
    def __init__(self, steps):
        super().__init__(); self.steps = nn.ModuleList(steps)
    def forward(self, x, prev, *hs):
        ps, outs, k = [], [], 0
        for s in self.steps:
            if isinstance(s, LRUStep):
                o = s(x, prev, *hs[k:k + s.Lr]); ps.append(o[0]); outs += list(o[1:]); k += s.Lr
            else:
                p, hn = s(x, prev, hs[k]); ps.append(p); outs.append(hn); k += 1
        return (torch.stack(ps).mean(0),) + tuple(outs)


def state_shapes(steps):
    sh = []
    for s in steps:
        if isinstance(s, LRUStep): sh += [(1, 2 * n) for n in s.N]
        else: sh.append((s.Lr, 1, s.H))
    return sh


if __name__ == '__main__':
    out = sys.argv[1]; cks = sys.argv[2:]; os.makedirs(out, exist_ok=True); steps, models = [], []
    for c in cks:
        ck = torch.load(c, weights_only=False, map_location='cpu'); m = Net(ck['dscale'], **ck['cfg']); m.load_state_dict(ck['sd']); m.eval(); models.append(m)
        steps.append(LRUStep(m).eval() if ck['cfg']['cell'].startswith('lru') else GRUStep(m).eval())
    cb = Combo(steps).eval(); shp = state_shapes(steps); x = torch.randn(1, NF); hs = [torch.zeros(s) for s in shp]
    names = ['x', 'prev'] + [f'h{i}' for i in range(len(shp))]
    torch.onnx.export(cb, (x, x.clone(), *hs), os.path.join(out, 'model.onnx'), input_names=names, output_names=['p'] + [f'ho{i}' for i in range(len(shp))], opset_version=17, dynamo=False)
    open(os.path.join(out, 'solution.py'), 'w').write(SOL)
    with zipfile.ZipFile(out.rstrip('/') + '.zip', 'w', zipfile.ZIP_DEFLATED) as z:
        for f in ('solution.py', 'model.onnx'): z.write(os.path.join(out, f), f)
    VX = np.load('/workspace/cx/data/valid_x.npy', mmap_mode='r'); xs = np.asarray(VX[7][:2000], dtype=np.float32)
    with torch.no_grad(): ref = np.mean([m(torch.from_numpy(xs[None]))[0][0, :, :2].numpy() for m in models], 0)
    import onnxruntime as ort
    s = ort.InferenceSession(os.path.join(out, 'model.onnx'), providers=['CPUExecutionProvider'])
    h = [np.zeros(sh, np.float32) for sh in shp]; prev = xs[:1]; res = []
    for t in range(2000):
        o = s.run(None, dict(x=xs[t:t + 1], prev=prev, **{f'h{i}': h[i] for i in range(len(shp))})); h = o[1:]; prev = xs[t:t + 1]; res.append(o[0][0])
    print('parity max |onnx - torch mean|:', np.abs(np.stack(res) - ref).max(), '| zip MB', round(os.path.getsize(out.rstrip('/') + '.zip') / 1e6, 2))
