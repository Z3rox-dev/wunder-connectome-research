"""Export a trained minGRU checkpoint as a single-row streaming ONNX graph + onnxruntime submission (same solution.py as the LRU).
usage: python export_mingru_onnx.py <ckpt> <out_dir>"""
import sys, os, zipfile, numpy as np, torch, torch.nn as nn
sys.path.insert(0, '/workspace/cx')
from common import Net, NF
from export_lru_onnx import SOL


class MinGRUStep(nn.Module):
    def __init__(self, m):
        super().__init__()
        r = m.rnn; self.Lr = len(r.cells)
        self.register_buffer('dscale', m.feat.dscale.clone())
        self.inp = r.inp; self.n1 = r.n1; self.n2 = r.n2; self.cells = r.cells; self.mlps = r.mlps; self.head = m.head
        self.register_buffer('m1', m.m1.clone()); self.register_buffer('m0', m.m0.clone())
        self.N = [c.H for c in r.cells]; self.C = m.m1.shape[1]

    def forward(self, x, prev, *hs):
        d = ((x - prev) * self.dscale).clamp(-5, 5)
        z = self.inp(torch.cat([x, d], -1)); outs = []
        for i in range(self.Lr):
            c = self.cells[i]; k, hx = c.lin(self.n1[i](z)).chunk(2, -1)
            g = torch.where(hx >= 0, hx + 0.5, torch.sigmoid(hx)); a = torch.sigmoid(k)
            hn = hs[i] + a * (g - hs[i]); outs.append(hn)
            z = z + c.out(hn); z = z + self.mlps[i](self.n2[i](z))
        pr = self.head(z).view(1, 2, self.C).softmax(-1)
        return ((pr * self.m1).sum(-1) / ((pr * self.m0).sum(-1) + 1e-4),) + tuple(outs)


if __name__ == '__main__':
    ckp, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
    ck = torch.load(ckp, weights_only=False, map_location='cpu'); m = Net(ck['dscale'], **ck['cfg']); m.load_state_dict(ck['sd']); m.eval()
    st = MinGRUStep(m).eval()
    x = torch.randn(1, NF); hs = [torch.zeros(1, n) for n in st.N]
    names = ['x', 'prev'] + [f'h{i}' for i in range(st.Lr)]
    torch.onnx.export(st, (x, x.clone(), *hs), os.path.join(out, 'model.onnx'), input_names=names, output_names=['p'] + [f'ho{i}' for i in range(st.Lr)], opset_version=17, dynamo=False)
    open(os.path.join(out, 'solution.py'), 'w').write(SOL.replace('deep LRU (state-space)', 'minGRU'))
    with zipfile.ZipFile(out.rstrip('/') + '.zip', 'w', zipfile.ZIP_DEFLATED) as z:
        for f in ('solution.py', 'model.onnx'): z.write(os.path.join(out, f), f)
    VX = np.load('/workspace/cx/data/valid_x.npy', mmap_mode='r'); xs = np.asarray(VX[7][:2000], dtype=np.float32)
    with torch.no_grad(): ref = m(torch.from_numpy(xs[None]))[0][0, :, :2].numpy()
    import onnxruntime as ort
    s = ort.InferenceSession(os.path.join(out, 'model.onnx'), providers=['CPUExecutionProvider'])
    h = [np.zeros((1, n), np.float32) for n in st.N]; prev = xs[:1]; res = []
    for t in range(2000):
        o = s.run(None, dict(x=xs[t:t + 1], prev=prev, **{f'h{i}': h[i] for i in range(st.Lr)})); h = o[1:]; prev = xs[t:t + 1]; res.append(o[0][0])
    print('parity max |onnx - torch|:', np.abs(np.stack(res) - ref).max(), '| zip MB', round(os.path.getsize(out.rstrip('/') + '.zip') / 1e6, 2))
