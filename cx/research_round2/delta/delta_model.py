"""Isolated delta-rule backbone; shared existing LOB front end and loss.

Uses FLA's MIT-licensed gated-delta-rule kernel, pinned by manifest. This is
a small LOB-specific backbone, not a reproduction of the full NLP architecture.
"""
import os
from pathlib import Path
import sys
os.environ['CX_FASTSCAN'] = '1'
os.environ['TORCH_NT'] = '1'
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / 'vendor/deps'), str(HERE / 'vendor/flash-linear-attention'), '/workspace/cx']
import torch
from torch import nn
from torch.nn import functional as F
from fla.ops.gated_delta_rule import chunk_gated_delta_rule
from common import Net


class DeltaLayer(nn.Module):
    def __init__(self, d=192, heads=3, keydim=32):
        super().__init__()
        self.heads, self.keydim, self.valuedim = heads, keydim, d // heads
        self.q = nn.Linear(d, heads * keydim, bias=False)
        self.k = nn.Linear(d, heads * keydim, bias=False)
        self.v = nn.Linear(d, d, bias=False)
        self.beta = nn.Linear(d, heads)
        self.forget = nn.Linear(d, heads)
        self.gate = nn.Linear(d, d)
        self.out = nn.Linear(d, d, bias=False)
        self.norm_weight = nn.Parameter(torch.ones(heads, d // heads))
        nn.init.zeros_(self.forget.weight)
        with torch.no_grad(): self.forget.bias.copy_(torch.linspace(3., 7., heads))
        nn.init.zeros_(self.beta.weight); nn.init.zeros_(self.beta.bias)

    def forward(self, u, state=None):
        B, T, D = u.shape
        q = self.q(u).reshape(B, T, self.heads, self.keydim).contiguous()
        k = self.k(u).reshape(B, T, self.heads, self.keydim).contiguous()
        v = self.v(u).reshape(B, T, self.heads, self.valuedim).contiguous()
        g = F.logsigmoid(self.forget(u).float()).contiguous()
        beta = self.beta(u).float().sigmoid().contiguous()
        o, h = chunk_gated_delta_rule(q=q, k=k, v=v, g=g, beta=beta,
                                     scale=1., initial_state=state, output_final_state=True,
                                     use_qk_l2norm_in_kernel=True)
        o = o.float()
        o = o * torch.rsqrt(o.square().mean(-1, keepdim=True) + 1e-5)
        o = (o * self.norm_weight).reshape(B, T, D)
        return self.out((o * F.silu(self.gate(u).float())).to(u.dtype)), h


class DeltaNet(nn.Module):
    def __init__(self, inp, d=192, layers=2):
        super().__init__()
        self.inp = nn.Linear(inp, d)
        self.n1 = nn.ModuleList([nn.LayerNorm(d) for _ in range(layers)])
        self.n2 = nn.ModuleList([nn.LayerNorm(d) for _ in range(layers)])
        self.cells = nn.ModuleList([DeltaLayer(d) for _ in range(layers)])
        self.mlps = nn.ModuleList([nn.Sequential(nn.Linear(d, 2*d), nn.GLU(-1)) for _ in range(layers)])
        self.hidden_size = d

    def forward(self, f, hist=None):
        x = self.inp(f); states = []
        for i, cell in enumerate(self.cells):
            y, h = cell(self.n1[i](x), None if hist is None else hist[i])
            x = x + y
            x = x + self.mlps[i](self.n2[i](x))
            states.append(h.detach())
        return x, tuple(states)


def build(kind, dscale, seed=300):
    torch.manual_seed(seed)
    model = Net(dscale, hid=192, layers=2, cell='mingru-H192', unmix=1,
                sside=48, hier=128, dist=15)
    if kind == 'delta':
        model.rnn = DeltaNet(model.rnn.inp.in_features, 192, 2)
    elif kind != 'mingru':
        raise ValueError(kind)
    return model
