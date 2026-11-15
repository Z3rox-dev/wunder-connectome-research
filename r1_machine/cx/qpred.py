"""Predictions of checkpoints on ALL valid sequences -> q_NAME.npz (float16), with the environment switches of the caller (CX_QTD, CX_V32, CX_TAILX, CX_FASTSCAN...).
Usage: CX_QTD=1 CX_V32=1 CX_FASTSCAN=1 python qpred.py OUTDIR NAME1 NAME2 ..."""
import numpy as np, sys, os, torch
sys.path.insert(0, '/workspace/cx'); os.chdir('/workspace/cx')
from common import *
OUT = sys.argv[1]; VX, VY = load('valid')
for n in sys.argv[2:]:
    ck = torch.load(f'runs/{n}.pt', weights_only=False); m = Net(ck['dscale'], **ck['cfg']).cuda(); m.load_state_dict(ck['sd']); m.eval()
    v = predict(m, VX, np.arange(len(VX)), bs=16); np.savez(OUT + f'q_{n}.npz', v=v.astype(np.float16)); print(n, 'done', v.shape, flush=True); del m; torch.cuda.empty_cache()
