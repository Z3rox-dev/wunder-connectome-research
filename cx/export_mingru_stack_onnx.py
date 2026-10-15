"""Export K same-shape minGRU checkpoints as ONE single-row ONNX graph with the models stacked along a batch axis (batched MatMuls),
so the per-op overhead is paid once; output = mean of the K readouts.  usage: python export_mingru_stack_onnx.py <out_dir> <ckpt> [<ckpt> ...]"""
import sys, os, zipfile, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, '/workspace/cx')
from common import Net, NF
from export_lru_onnx import SOL


class Stack(nn.Module):
    def __init__(self, ms):
        super().__init__()
        S = lambda f: nn.Parameter(torch.stack([f(m).detach().float() for m in ms]), requires_grad=False)
        r0 = ms[0].rnn; self.Lr = len(r0.cells); self.d = r0.hidden_size; self.H = [c.H for c in r0.cells]; self.K = len(ms); self.C = ms[0].m1.shape[1]
        self.register_buffer('dscale', ms[0].feat.dscale.clone())
        for m in ms: assert torch.equal(m.feat.dscale, ms[0].feat.dscale)
        self.Wi = S(lambda m: m.rnn.inp.weight.t()); self.bi = S(lambda m: m.rnn.inp.bias[None])
        for l in range(self.Lr):
            setattr(self, f'g1{l}', S(lambda m: m.rnn.n1[l].weight[None])); setattr(self, f'b1{l}', S(lambda m: m.rnn.n1[l].bias[None]))
            setattr(self, f'g2{l}', S(lambda m: m.rnn.n2[l].weight[None])); setattr(self, f'b2{l}', S(lambda m: m.rnn.n2[l].bias[None]))
            setattr(self, f'Wl{l}', S(lambda m: m.rnn.cells[l].lin.weight.t())); setattr(self, f'bl{l}', S(lambda m: m.rnn.cells[l].lin.bias[None]))
            setattr(self, f'Wo{l}', S(lambda m: m.rnn.cells[l].out.weight.t())); setattr(self, f'bo{l}', S(lambda m: m.rnn.cells[l].out.bias[None]))
            setattr(self, f'Wm{l}', S(lambda m: m.rnn.mlps[l][0].weight.t())); setattr(self, f'bm{l}', S(lambda m: m.rnn.mlps[l][0].bias[None]))
        self.Wh = S(lambda m: m.head.weight.t()); self.bh = S(lambda m: m.head.bias[None])
        self.m1 = S(lambda m: m.m1); self.m0 = S(lambda m: m.m0)

    def forward(self, x, prev, *hs):
        d = ((x - prev) * self.dscale).clamp(-5, 5)
        z = torch.matmul(torch.cat([x, d], -1), self.Wi) + self.bi                     # (K,1,d)
        outs = []; g_ = lambda n, l: getattr(self, f'{n}{l}')
        for l in range(self.Lr):
            u = F.layer_norm(z, (self.d,)) * g_('g1', l) + g_('b1', l)
            a = torch.matmul(u, g_('Wl', l)) + g_('bl', l); H = self.H[l]; k = a[..., :H]; hx = a[..., H:]
            g = torch.where(hx >= 0, hx + 0.5, torch.sigmoid(hx)); hn = hs[l] + torch.sigmoid(k) * (g - hs[l]); outs.append(hn)
            z = z + torch.matmul(hn, g_('Wo', l)) + g_('bo', l)
            v = torch.matmul(F.layer_norm(z, (self.d,)) * g_('g2', l) + g_('b2', l), g_('Wm', l)) + g_('bm', l)
            z = z + v[..., :self.d] * torch.sigmoid(v[..., self.d:])
        pr = (torch.matmul(z, self.Wh) + self.bh).view(self.K, 2, self.C).softmax(-1)
        p = (pr * self.m1).sum(-1) / ((pr * self.m0).sum(-1) + 1e-4)                    # (K,2)
        return (p.mean(0, keepdim=True),) + tuple(outs)


if __name__ == '__main__':
    out = sys.argv[1]; cks = sys.argv[2:]; os.makedirs(out, exist_ok=True); ms = []
    for c in cks:
        ck = torch.load(c, weights_only=False, map_location='cpu'); m = Net(ck['dscale'], **ck['cfg']); m.load_state_dict(ck['sd']); m.eval(); ms.append(m)
    st = Stack(ms).eval(); K = len(ms)
    x = torch.randn(1, NF); hs = [torch.zeros(K, 1, h) for h in st.H]
    names = ['x', 'prev'] + [f'h{i}' for i in range(st.Lr)]
    torch.onnx.export(st, (x, x.clone(), *hs), os.path.join(out, 'model.onnx'), input_names=names, output_names=['p'] + [f'ho{i}' for i in range(st.Lr)], opset_version=17, dynamo=False)
    open(os.path.join(out, 'solution.py'), 'w').write(SOL.replace('deep LRU (state-space) network', f'stack of {K} minGRU networks (averaged)'))
    with zipfile.ZipFile(out.rstrip('/') + '.zip', 'w', zipfile.ZIP_DEFLATED) as z:
        for f in ('solution.py', 'model.onnx'): z.write(os.path.join(out, f), f)
    VX = np.load('/workspace/cx/data/valid_x.npy', mmap_mode='r'); xs = np.asarray(VX[7][:2000], dtype=np.float32)
    with torch.no_grad(): ref = np.mean([m(torch.from_numpy(xs[None]))[0][0, :, :2].numpy() for m in ms], 0)
    import onnxruntime as ort
    s = ort.InferenceSession(os.path.join(out, 'model.onnx'), providers=['CPUExecutionProvider'])
    h = [np.zeros((K, 1, n), np.float32) for n in st.H]; prev = xs[:1]; res = []
    for t in range(2000):
        o = s.run(None, dict(x=xs[t:t + 1], prev=prev, **{f'h{i}': h[i] for i in range(st.Lr)})); h = o[1:]; prev = xs[t:t + 1]; res.append(o[0][0])
    print('parity max |onnx - torch mean|:', np.abs(np.stack(res) - ref).max(), '| zip MB', round(os.path.getsize(out.rstrip('/') + '.zip') / 1e6, 2))
