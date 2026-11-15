"""Leaner single-row ONNX export of an LRU checkpoint (fewer graph nodes -> less onnxruntime dispatch overhead):
recurrence as one MatMul with a real 2Nx2N block matrix, C h + D u as one MatMul on [h, u], readout as one MatMul with [m1 | m0]."""
import sys, os, zipfile, numpy as np, torch, torch.nn as nn
sys.path.insert(0, '/workspace/cx')
from common import Net, NF
from export_lru_onnx import SOL


class LRUStep2(nn.Module):
    def __init__(self, m):
        super().__init__()
        r = m.rnn; self.Lr = len(r.lrus); C = self.C = m.m1.shape[1]
        self.register_buffer('dscale', m.feat.dscale.clone()); self.inp = r.inp; self.norms = r.norms; self.mlps = r.mlps; self.head = m.head
        Mr = torch.zeros(2, 2 * C, 4)                           # readout: (pr flattened over 2 targets x C) @ Mr -> [num0, num1, den0, den1]
        for t in range(2): Mr[t, t * C:(t + 1) * C, t] = m.m1[t]; Mr[t, t * C:(t + 1) * C, 2 + t] = m.m0[t]
        self.register_buffer('Mr', Mr.sum(0))
        self.N = []
        for i, l in enumerate(r.lrus):
            with torch.no_grad():
                lam = l.lam(); gam = torch.sqrt(1 - lam.abs() ** 2); N = lam.shape[0]; self.N.append(N)
                Bc = torch.complex(l.B_re, l.B_im) * gam[:, None]
                self.register_buffer(f'Bt{i}', torch.cat([Bc.real, Bc.imag], 0).t().contiguous())           # (d, 2N)
                A = torch.zeros(2 * N, 2 * N); lr, li = lam.real, lam.imag; idx = torch.arange(N)
                A[idx, idx] = lr; A[N + idx, N + idx] = lr; A[N + idx, idx] = -li; A[idx, N + idx] = li     # row-vector convention: hn = h @ A
                self.register_buffer(f'A{i}', A)
                d = l.D.shape[0]; CD = torch.cat([torch.cat([l.C_re, -l.C_im], 1).t(), torch.diag(l.D)], 0)   # [h(2N), u(d)] @ CD -> y
                self.register_buffer(f'CD{i}', CD.contiguous())
    def forward(self, x, prev, *hs):
        d = ((x - prev) * self.dscale).clamp(-5, 5)
        z = self.inp(torch.cat([x, d], -1)); outs = []
        for i in range(self.Lr):
            u = self.norms[i](z); hn = hs[i] @ getattr(self, f'A{i}') + u @ getattr(self, f'Bt{i}')
            y = torch.cat([hn, u], -1) @ getattr(self, f'CD{i}')
            z = z + self.mlps[i](torch.nn.functional.gelu(y)); outs.append(hn)
        pr = self.head(z).view(2, self.C).softmax(-1).reshape(1, 2 * self.C)
        nd = pr @ self.Mr
        return (nd[:, :2] / (nd[:, 2:] + 1e-4),) + tuple(outs)


if __name__ == '__main__':
    ckp, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
    ck = torch.load(ckp, weights_only=False, map_location='cpu'); m = Net(ck['dscale'], **ck['cfg']); m.load_state_dict(ck['sd']); m.eval()
    st = LRUStep2(m).eval(); x = torch.randn(1, NF); hs = [torch.zeros(1, 2 * n) for n in st.N]
    names = ['x', 'prev'] + [f'h{i}' for i in range(st.Lr)]
    torch.onnx.export(st, (x, x.clone(), *hs), os.path.join(out, 'model.onnx'), input_names=names, output_names=['p'] + [f'ho{i}' for i in range(st.Lr)], opset_version=17, dynamo=False)
    open(os.path.join(out, 'solution.py'), 'w').write(SOL)
    with zipfile.ZipFile(out.rstrip('/') + '.zip', 'w', zipfile.ZIP_DEFLATED) as z:
        for f in ('solution.py', 'model.onnx'): z.write(os.path.join(out, f), f)
    VX = np.load('/workspace/cx/data/valid_x.npy', mmap_mode='r'); xs = np.asarray(VX[7][:2000], dtype=np.float32)
    with torch.no_grad(): ref = m(torch.from_numpy(xs[None]))[0][0, :, :2].numpy()
    import onnxruntime as ort, onnx
    s = ort.InferenceSession(os.path.join(out, 'model.onnx'), providers=['CPUExecutionProvider'])
    h = [np.zeros((1, 2 * n), np.float32) for n in st.N]; prev = xs[:1]; res = []
    for t in range(2000):
        o = s.run(None, dict(x=xs[t:t + 1], prev=prev, **{f'h{i}': h[i] for i in range(st.Lr)})); h = o[1:]; prev = xs[t:t + 1]; res.append(o[0][0])
    print('nodi', len(onnx.load(os.path.join(out, 'model.onnx')).graph.node), '| parity max |onnx - torch|:', np.abs(np.stack(res) - ref).max())
