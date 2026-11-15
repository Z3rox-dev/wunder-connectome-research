"""Isolated LoRA pilot: frozen Train-only minGRU, V1 fit624/tune312 only.

No V2 path is implemented. Explicit warmup99 precedes causal, fixed routing.
"""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'TORCH_NT'):
    os.environ[key] = '1'
os.environ['CX_FASTSCAN'] = '1'
import argparse
import copy
import hashlib
import importlib.util
import json
import math
import sys
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = Path('/workspace/cx')
sys.path.insert(0, str(ROOT))
# Load exact earlier code under a private name: never alter live common.py.
spec = importlib.util.spec_from_file_location('adapter_common_frozen', HERE/'common_frozen.py')
common = importlib.util.module_from_spec(spec)
spec.loader.exec_module(common)
SOURCE = ROOT/'runs/LE8TM_s700_last.pt'
HEAD = ROOT/'research_round3/finetune/headonly_LE8TM_s700/lambda_0_s81103/epoch3.pt'
FT = ROOT/'research_round3/finetune/lambda_0_s81103/epoch3.pt'
ORIGINAL_PROTOCOL = ROOT/'research_round3/finetune/protocol.json'
CLF = ROOT/'runs/regime_clf.npz'
SEED, BS, EPOCHS, CHUNK = 81103, 8, 3, 1000
EXPECTED_COMMON = '59665459a0bc8c1a289f476410036e757d510465538a9f63d75089f46b1901f1'


def sha(path):
    with open(path, 'rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def route_first99(x, clf):
    assert x.shape[1:] == (99, 112), x.shape
    x = x.astype(np.float64)
    d = np.abs(np.diff(x, axis=1))
    feat = np.concatenate([x.mean(1), x.std(1), d.mean(1), (d > 1e-6).mean(1)], axis=1)
    return np.argmax((feat-clf['mu'])/clf['sd'] @ clf['coef'].T + clf['b'], axis=1)


class LowRankLinear(nn.Module):
    def __init__(self, base, groups, rank):
        super().__init__()
        self.base = base
        self.groups, self.rank = groups, rank
        self.A = nn.Parameter(torch.empty(groups, rank, base.in_features))
        self.B = nn.Parameter(torch.zeros(groups, base.out_features, rank))
        nn.init.normal_(self.A, std=1/math.sqrt(base.in_features))
        self.route = None

    def forward(self, x):
        result = self.base(x)
        if self.route is None:
            return result
        rr = self.route if self.groups == 4 else torch.zeros_like(self.route)
        low = torch.bmm(x, self.A[rr].transpose(1, 2))
        return result + torch.bmm(low, self.B[rr].transpose(1, 2))


class AdapterModel(nn.Module):
    def __init__(self, kind, checkpoint=SOURCE, device='cuda'):
        super().__init__()
        self.kind = kind
        self.ck = torch.load(checkpoint, map_location='cpu', weights_only=False)
        self.core = common.Net(self.ck['dscale'], **self.ck['cfg'])
        self.core.load_state_dict(self.ck['sd'], strict=True)
        self.core.requires_grad_(False)
        self.core.head.requires_grad_(True)
        if kind != 'head':
            groups, rank = (1, 32) if kind == 'shared' else (4, 8)
            for cell in self.core.rnn.cells:
                assert isinstance(cell, common.MinGRULayer)
                cell.lin = LowRankLinear(cell.lin, groups, rank)
        self.clf = dict(np.load(CLF))
        self.to(device)

    def set_route(self, route):
        for cell in self.core.rnn.cells:
            if isinstance(cell.lin, LowRankLinear):
                cell.lin.route = route

    def begin(self, first99):
        assert first99.shape[1] == 99
        self.set_route(None)
        with torch.no_grad():
            out, state = self.core(first99, None)
        route = torch.as_tensor(route_first99(first99.detach().float().cpu().numpy(), self.clf),
                                device=first99.device)
        self.set_route(route)
        return out, common.detach(state), route

    def forward(self, x, state):
        return self.core(x, state)

    def body_unchanged(self):
        for name, value in self.core.state_dict().items():
            if name.startswith('head.') or name.endswith(('.A', '.B')):
                continue
            original_name = name.replace('.lin.base.', '.lin.')
            assert torch.equal(value.cpu(), self.ck['sd'][original_name].cpu()), name
        return True


def data_loss(out, yy, rr):
    p = out[..., :2].reshape(-1, 2).float()
    yy, rr = yy.reshape(-1, 2), rr.reshape(-1)
    ww = yy.abs()*rr[:, None]
    logits = out[..., 2:].reshape(-1, 2, 15).float()
    edges = torch.as_tensor(common.EDGES, device=out.device)
    ce = sum(F.cross_entropy(logits[:, k], torch.bucketize(yy[:, k].contiguous(), edges),
                             reduction='none') for k in range(2))
    return common.wcorr_loss(p, yy, ww) + .1*(ww*(p-yy).square()).sum()/ww.sum().clamp_min(1e-8) + (ce*rr).sum()/rr.sum().clamp_min(1e-8)


def moments(y, p, m):
    y, p = np.clip(y, -2, 2).astype(np.float64), np.clip(p, -2, 2).astype(np.float64)
    w = np.abs(y)*m[..., None]
    return np.stack([w.sum(1), (w*y).sum(1), (w*p).sum(1), (w*y*y).sum(1),
                     (w*p*p).sum(1), (w*y*p).sum(1)], -1)


def score(a):
    sw, sy, sp, syy, spp, syp = a.sum(0).T
    return (syp-sy*sp/sw)/np.sqrt(np.maximum(syy-sy*sy/sw, 1e-30)*np.maximum(spp-sp*sp/sw, 1e-30))


@torch.no_grad()
def evaluate(model, ids, x, y, mask, bs=BS):
    model.eval()
    stats = []
    for start in range(0, len(ids), bs):
        ix = ids[start:start+bs]
        xx = torch.from_numpy(np.asarray(x[ix], np.float32)).cuda()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            warm, state, _ = model.begin(xx[:, :99])
            pp = [warm[..., :2].float().cpu().numpy()]
            for a, b in [(99, 1000)]+[(t, t+CHUNK) for t in range(1000, 20000, CHUNK)]:
                out, state = model(xx[:, a:b], state)
                pp.append(out[..., :2].float().cpu().numpy())
        mm = np.array(mask[ix]); mm[:, :99] = False
        stats.append(moments(np.asarray(y[ix]), np.concatenate(pp, axis=1), mm))
    return np.concatenate(stats)


def setup():
    torch.set_num_threads(1)
    torch.manual_seed(SEED); np.random.seed(SEED)
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(.12, 3*1024**3/total))


def prepare():
    assert sha(HERE/'common_frozen.py') == EXPECTED_COMMON
    old = json.loads(ORIGINAL_PROTOCOL.read_text())
    assert sha(SOURCE) == old['source_sha256']
    head = torch.load(HEAD, map_location='cpu', weights_only=False)['manifest']
    assert head['fit_indices'] == old['fit_indices'] and head['tune_indices'] == old['tune_indices']
    model = AdapterModel('shared', device='cpu')
    count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    other = AdapterModel('regime', device='cpu')
    assert count == sum(p.numel() for p in other.parameters() if p.requires_grad) == 42654
    protocol = {
        'source': str(SOURCE), 'source_sha256': sha(SOURCE),
        'source_training': old['source_training'], 'legacy_auxiliary_caveat': old['legacy_auxiliary_caveat'],
        'fit_indices': old['fit_indices'], 'tune_indices': old['tune_indices'],
        'seed': SEED, 'epochs': EPOCHS, 'batch_size': BS, 'optimizer_steps_per_batch': 20,
        'optimizer': old['optimizer'], 'loss': old['loss'],
        'arms': {'head': {'groups': 0, 'rank': 0}, 'shared': {'groups': 1, 'rank': 32}, 'regime': {'groups': 4, 'rank': 8}},
        'trainable_parameters': count, 'adapter_parameters': 36864, 'head_parameters': 5790,
        'initialization': 'A Gaussian std 1/sqrt(192), B zero, scale alpha/r = 1; identical global parameter budget, different rank active per sequence (32 versus 8)',
        'location': 'Each minGRU cell.lin input-to-gate and candidate projection; both cell.out and all other body weights frozen',
        'routing': 'Existing regime classifier from raw first99 only, fixed thereafter; no prediction mask influences state or route',
        'warmup': 'All adapters off first99; prefill99 then training901 + 19*1000, 20 optimizer steps per batch, warm has no loss',
        'selection': 'Primary comparison fixed epoch3 for both adapter arms versus maximum of existing head-only epoch3 and newly matched head-only99 epoch3. Epoch1/2 are diagnostics only. Candidate must beat this head-only control by >=0.0002 on V1tune to request further confirmation; max epoch3 wins, shared tie-break. Regime-specific benefit additionally requires regime > shared.',
        'v2_policy': 'No V2 inference implemented. New exploratory hypothesis after previous V2 results; any further V2 requires separate preregistration and parent lock.',
        'head_control': str(HEAD), 'full_ft_diagnostic': str(FT),
        'runtime_budget': 'three sequential jobs, <=3GiB each, <=30MiB artifacts estimate, no new rental',
        'pretraining_amendment': 'Verification before training found BF16 chunk99 boundary changes: prediction max .0063983, mean 2.9433e-5 on four Train-fit sequences. Add matched head-only99 control, keeping existing head-only as additional comparator. Original protocol retained as protocol_before_boundary_check.json. No new model score read before this amendment.',
        'sources': {str(p): sha(p) for p in [Path(__file__), HERE/'verify.py', HERE/'common_frozen.py', ORIGINAL_PROTOCOL, SOURCE, HEAD, FT, CLF, ROOT/'linscan.py']},
        'references': ['https://arxiv.org/abs/2106.09685'],
        'literature_limit': 'Original LoRA study concerns language models; minGRU and market regimes are our exploratory transfer.'}
    path = HERE/'protocol.json'
    if path.exists():
        raise RuntimeError('Protocol already exists; preserve original')
    path.write_text(json.dumps(protocol, indent=2)+'\n')
    print(json.dumps({'protocol': str(path), 'parameters': count}))


def verify_sources():
    protocol = json.loads((HERE/'protocol.json').read_text())
    for name, digest in protocol['sources'].items():
        assert sha(name) == digest, name
    return protocol


def train(kind):
    setup()
    protocol = verify_sources()
    assert json.loads((HERE/'verification.json').read_text())['passed']
    work = HERE/kind
    work.mkdir(exist_ok=True)
    assert not (work/'manifest.json').exists(), 'No overwrite of previous run'
    fit, tune = np.array(protocol['fit_indices']), np.array(protocol['tune_indices'])
    X, Y = common.load('valid')
    M = np.load(ROOT/'data/valid_m.npy', mmap_mode='r')
    model = AdapterModel(kind)
    params = [p for p in model.parameters() if p.requires_grad]
    meta = {**protocol, 'kind': kind, 'protocol_sha256': sha(HERE/'protocol.json'),
            'trainable_names': [n for n,p in model.named_parameters() if p.requires_grad]}
    (work/'manifest.json').write_text(json.dumps(meta, indent=2)+'\n')
    opt = torch.optim.AdamW(params, lr=2e-4, weight_decay=.01, fused=True)
    steps = EPOCHS*((len(fit)+BS-1)//BS)*20
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-4, total_steps=steps, pct_start=.05, final_div_factor=50)
    rng = np.random.default_rng(SEED+1)
    history, begin = [], time.time()
    for ep in range(1, EPOCHS+1):
        model.train(); order = rng.permutation(fit); loss_sum = 0.; nloss = 0
        for b, start in enumerate(range(0, len(order), BS)):
            ix = order[start:start+BS]
            xx = torch.from_numpy(np.asarray(X[ix], np.float32)).cuda()
            yy = torch.from_numpy(np.asarray(Y[ix], np.float32)).cuda().clamp(-2, 2)
            rw = torch.from_numpy(np.asarray(M[ix], np.float32)).cuda()+.1
            with torch.autocast('cuda', dtype=torch.bfloat16):
                _, state, _ = model.begin(xx[:, :99])
            for a, z in [(99, 1000)]+[(t, t+CHUNK) for t in range(1000, 20000, CHUNK)]:
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    out, state = model(xx[:, a:z], state)
                state = common.detach(state)
                loss = data_loss(out, yy[:, a:z], rw[:, a:z])
                loss.backward(); nn.utils.clip_grad_norm_(params, 1.)
                opt.step(); sched.step()
                loss_sum += float(loss.detach()); nloss += 1
            if b % 16 == 0:
                print(json.dumps({'kind': kind, 'epoch': ep, 'batch': b, 'loss': loss_sum/nloss, 'seconds': time.time()-begin}), flush=True)
        model.body_unchanged()
        stats = evaluate(model, tune, X, Y, M)
        ss = score(stats)
        item = {'epoch': ep, 'score': ss.tolist(), 'mean': float(ss.mean()), 'seconds': time.time()-begin}
        history.append(item)
        np.save(work/f'epoch{ep}_v1_moments.npy', stats)
        torch.save({'cfg': model.ck['cfg'], 'dscale': model.ck['dscale'], 'sd': model.state_dict(),
                    'kind': kind, 'history': history, 'manifest': meta}, work/f'epoch{ep}.pt')
        (work/'history.json').write_text(json.dumps(history, indent=2)+'\n')
        print(json.dumps({'completed': item, 'kind': kind}), flush=True)
    result = {'kind': kind, 'epoch': 3, 'mean': history[-1]['mean'], 'seconds': time.time()-begin,
              'peak_bytes': torch.cuda.max_memory_allocated(), 'frozen_body_unchanged': model.body_unchanged(),
              'checkpoint_sha256': sha(work/'epoch3.pt')}
    (work/'result.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('phase', choices=['prepare', 'train'])
    ap.add_argument('--kind', choices=['head', 'shared', 'regime'])
    args = ap.parse_args()
    if args.phase == 'prepare':
        prepare()
    else:
        assert args.kind
        train(args.kind)
