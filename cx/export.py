"""Export a trained Net to (a) a single-step ONNX graph with explicit cell math, (b) npz weights for numpy."""
import numpy as np, torch, torch.nn as nn, sys
from common import *

class Step(nn.Module):
    """One streaming step. state vector s = [prev_x(112), h_0(H), h_1(H), ...] (flat) so only one tensor crosses the boundary."""
    def __init__(self, net):
        super().__init__()
        self.net = net; self.H = net.rnn.hidden_size; self.Lr = net.rnn.num_layers
        self.use_diff = net.feat.use_diff
    def forward(self, x, s):
        # x (112,), s (112 + Lr*H,)
        H = self.H; F = torch.nn.functional
        x = x[None]; s = s[None]
        f = x
        if self.use_diff:
            d = ((x - s[:, :NF]) * self.net.feat.dscale).clamp(-5, 5)
            f = torch.cat([x, d], 1)
        if self.net.proj is not None: f = self.net.proj(f)
        hs = [x]
        for l in range(self.Lr):
            h = s[:, NF + l * H: NF + (l + 1) * H]
            Wi = getattr(self.net.rnn, f'weight_ih_l{l}'); Wh = getattr(self.net.rnn, f'weight_hh_l{l}')
            bi = getattr(self.net.rnn, f'bias_ih_l{l}'); bh = getattr(self.net.rnn, f'bias_hh_l{l}')
            gi = F.linear(f, Wi, bi); gh = F.linear(h, Wh, bh)
            rz = torch.sigmoid(gi[:, :2 * H] + gh[:, :2 * H])
            n = torch.tanh(gi[:, 2 * H:] + rz[:, :H] * gh[:, 2 * H:])
            h = n + rz[:, H:] * (h - n)
            hs.append(h); f = h
        y = self.net.head(f)
        return y[0], torch.cat(hs, 1)[0]

def load_net(path):
    ck = torch.load(path, weights_only=False, map_location='cpu')
    net = Net(ck['dscale'], **ck['cfg']); net.load_state_dict(ck['sd']); return net.eval()

def export_onnx(path, out):
    net = load_net(path); st = Step(net)
    x = torch.zeros(NF); s = torch.zeros(NF + st.Lr * st.H)
    torch.onnx.export(st, (x, s), out, input_names=['x', 's'], output_names=['y', 's2'], opset_version=17, dynamo=False)
    return NF + st.Lr * st.H

if __name__ == '__main__':
    print(export_onnx(sys.argv[1], sys.argv[2]))
