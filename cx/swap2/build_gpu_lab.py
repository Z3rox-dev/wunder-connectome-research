import numpy as np, torch, sys
sys.path.insert(0, '/workspace/cx'); from common import *
dev = 'cuda'
class Lab(torch.nn.Module):
    def __init__(s):
        super().__init__(); s.rnn = torch.nn.GRU(104, 256, 2, batch_first=True, bidirectional=True); s.head = torch.nn.Linear(512, 2)
    def forward(s, b):
        d = torch.zeros_like(b); d[:, 1:] = ((b[:, 1:] - b[:, :-1]) * s.ds).clamp(-5, 5)
        return s.head(s.rnn(torch.cat([b, d], -1))[0])
ck = torch.load('runs/labeler.pt'); LAB = Lab().to(dev); LAB.load_state_dict(ck['sd']); LAB.ds = ck['dscale'].to(dev); LAB.eval()
@torch.no_grad()
def lab(xb):       # xb (B,L,52) -> (B,L,2); windows of 2500 rows, keep the central 1700 (margins 400)
    out = torch.zeros(xb.shape[0], L, 2, device=dev); W, K, M = 2500, 1700, 400
    for c in range(0, L, K):
        a0 = max(0, c - M); a1 = min(L, a0 + W); a0 = max(0, a1 - W)
        with torch.autocast('cuda', dtype=torch.bfloat16): o = LAB(xb[:, a0:a1]).float()
        out[:, c:min(c + K, L)] = o[:, c - a0:c - a0 + min(K, L - c)]
    return out.clamp(-CLIP, CLIP)
