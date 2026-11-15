"""Controlled reference-anchored fine-tuning; no teacher and no V2 selection.

The source is a fixed Train-only checkpoint. New training uses only V1-fit.
All arms retain AdamW decay; L2-SP-inspired body anchoring is the sole change.
"""
import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'TORCH_NT'):
    os.environ[_k] = '1'
os.environ['CX_FASTSCAN'] = '1'
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, '/workspace/cx')
from common import Net, load, splits, detach, EDGES, wcorr_loss, wcorr_np

HERE = Path(__file__).resolve().parent
SOURCE = Path('/workspace/cx/runs/LE8TM_s700_last.pt')
SEED = 81103
LAMBDAS = [0., .01, .1, 1.]
EPOCHS, BS, CHUNK = 3, 8, 1000


def sha(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def moments(y, p, m):
    y = np.clip(y, -2, 2).astype(np.float64)
    p = np.clip(p, -2, 2).astype(np.float64)
    w = np.abs(y) * m[..., None]
    return np.stack([w.sum(1), (w*y).sum(1), (w*p).sum(1),
                     (w*y*y).sum(1), (w*p*p).sum(1), (w*y*p).sum(1)], -1)


def score_moments(a):
    sw, sy, sp, syy, spp, syp = a.sum(0).T
    return (syp - sy*sp/sw) / np.sqrt(np.maximum(syy-sy*sy/sw, 1e-30)
                                      * np.maximum(spp-sp*sp/sw, 1e-30))


def prepare():
    HERE.mkdir(parents=True, exist_ok=True)
    perm = np.random.RandomState(91339).permutation(splits()['v1'])
    fit, tune = np.sort(perm[:624]), np.sort(perm[624:])
    np.savez(HERE/'split_ids.npz', fit=fit, tune=tune)
    protocol = {
        'source_checkpoint': str(SOURCE), 'source_sha256': sha(SOURCE),
        'source_log': '/workspace/cx/logs/LE8TM_s700.log',
        'source_training': 'Train fit only, kd=0,vrep=0, fixed _last checkpoint',
        'legacy_auxiliary_caveat': 'Original Unmix and train mask model retained; their provenance is unchanged from round2.',
        'split_seed': 91339, 'fit_indices': fit.tolist(), 'tune_indices': tune.tolist(),
        'seed': SEED, 'lambdas': LAMBDAS, 'epochs': EPOCHS, 'batch_size': BS,
        'chunk_length': CHUNK, 'full_sequence_length': 20000, 'warmup_zero_weight': 99,
        'optimizer': 'AdamW lr2e-4 wd.01 fused, OneCycle max2e-4 pct_start.05 final_div50',
        'loss': 'wcorr_loss + .1 weightedMSE + sum_target_CE; rr=.1+trueMask; w=abs(clipped_y)*rr; y clip±2, p clipped in wcorr_loss but unclipped in MSE, as common recipe',
        'anchor': 'lambda/2 * sum body parameters squared distance to source; excludes head.*; ordinary AdamW wd.01 retained identically in all arms',
        'decoder': 'm1,m0 buffers fixed from source; no recalibration',
        'checkpoint_candidates': [0,1,2,3], 'selection': 'max global official score on V1-tune, earlier epoch/lower lambda tie-break',
        'v2_policy': 'Do not read V2 until choice lock written; historical V2 reuse acknowledged',
        'new_rentals': 0,
        'source_hashes': {str(p): sha(p) for p in [Path(__file__),Path('/workspace/cx/common.py')]},
    }
    (HERE/'protocol.json').write_text(json.dumps(protocol, indent=2)+'\n')
    return protocol


def setup():
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.12)
    np.random.seed(SEED); torch.manual_seed(SEED)


def make_model(checkpoint=SOURCE):
    ck = torch.load(checkpoint, map_location='cpu', weights_only=False)
    model = Net(ck['dscale'], **ck['cfg']).cuda()
    model.load_state_dict(ck['sd'])
    return model, ck


def data_loss(out, yy, rr):
    p = out[..., :2].reshape(-1, 2).float()
    yy = yy.reshape(-1, 2); rr = rr.reshape(-1)
    ww = yy.abs() * rr[:, None]
    logits = out[..., 2:].reshape(-1, 2, 15).float()
    edges = torch.as_tensor(EDGES, device=out.device)
    ce = sum(F.cross_entropy(logits[:, k], torch.bucketize(yy[:, k].contiguous(), edges),
                             reduction='none') for k in range(2))
    return (wcorr_loss(p, yy, ww)
            + .1*(ww*(p-yy).square()).sum()/ww.sum().clamp_min(1e-8)
            + (ce*rr).sum()/rr.sum().clamp_min(1e-8))


@torch.no_grad()
def evaluate(model, ids, x, y, mask, bs=BS):
    model.eval(); allstats = []
    for i in range(0, len(ids), bs):
        ix = ids[i:i+bs]
        xx = torch.from_numpy(np.asarray(x[ix], np.float32)).cuda()
        state = None; preds = []
        for t in range(0, 20000, CHUNK):
            with torch.autocast('cuda', dtype=torch.bfloat16):
                out, state = model(xx[:, t:t+CHUNK], state)
            preds.append(out[..., :2].float().cpu().numpy())
        pp = np.concatenate(preds, axis=1)
        mm = np.array(mask[ix]); mm[:, :99] = False
        allstats.append(moments(np.asarray(y[ix]), pp, mm))
    return np.concatenate(allstats)


def train(lam, seed=SEED, subdir=None):
    setup(); torch.manual_seed(seed); np.random.seed(seed)
    protocol = json.loads((HERE/'protocol.json').read_text())
    if sha(SOURCE) != protocol['source_sha256']:
        raise RuntimeError('source changed')
    fit = np.asarray(protocol['fit_indices']); tune = np.asarray(protocol['tune_indices'])
    X,Y = load('valid'); M = np.load('/workspace/cx/data/valid_m.npy', mmap_mode='r')
    model, ck = make_model()
    reference = {n: p.detach().clone() for n,p in model.named_parameters() if not n.startswith('head.')}
    body = [(n,p) for n,p in model.named_parameters() if n in reference]
    work = HERE/(subdir or f'lambda_{lam:g}_s{seed}')
    work.mkdir(exist_ok=True)
    nsteps = EPOCHS*((len(fit)+BS-1)//BS)*(20000//CHUNK)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=.01, fused=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-4, total_steps=nsteps,
                                               pct_start=.05, final_div_factor=50)
    meta = {**protocol, 'lambda': lam, 'seed': seed, 'work': str(work),
            'body_parameter_count': sum(p.numel() for _,p in body),
            'all_parameter_count': sum(p.numel() for p in model.parameters())}
    (work/'manifest.json').write_text(json.dumps(meta,indent=2)+'\n')
    start=time.time(); history=[]; best=-np.inf
    base_path=HERE/'baseline_v1_moments.npy'
    if base_path.exists(): stats=np.load(base_path)
    else:
        stats=evaluate(model,tune,X,Y,M);np.save(base_path,stats)
    ss=score_moments(stats)
    history.append({'epoch':0,'score':ss.tolist(),'mean':float(ss.mean()),'seconds':time.time()-start,'anchor_squared':0.})
    best=float(ss.mean())
    # Epoch0 stays represented by the source checkpoint; no mutable copy needed.
    chosen={'epoch':0,'source':str(SOURCE),'mean':best}
    order_rng=np.random.default_rng(seed+1)
    for ep in range(1,EPOCHS+1):
        model.train();order=order_rng.permutation(fit);loss_sum=0.;nloss=0
        for b,a in enumerate(range(0,len(order),BS)):
            ix=order[a:a+BS]
            x=torch.from_numpy(np.asarray(X[ix],np.float32)).cuda()
            y=torch.from_numpy(np.asarray(Y[ix],np.float32)).cuda().clamp(-2,2)
            rw=torch.from_numpy(np.asarray(M[ix],np.float32)).cuda()+.1;rw[:,:99]=0
            state=None
            for t in range(0,20000,CHUNK):
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16): out,state=model(x[:,t:t+CHUNK],state)
                state=detach(state)
                loss=data_loss(out,y[:,t:t+CHUNK],rw[:,t:t+CHUNK])
                if lam:
                    penalty=sum((p-reference[n]).square().sum() for n,p in body)
                    loss=loss+.5*lam*penalty
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                opt.step();sched.step();loss_sum+=float(loss.detach());nloss+=1
            if b%16==0:
                print(json.dumps({'lambda':lam,'seed':seed,'epoch':ep,'batch':b,'loss':loss_sum/nloss,'seconds':time.time()-start}),flush=True)
        stats=evaluate(model,tune,X,Y,M);ss=score_moments(stats)
        anchor=float(sum((p-reference[n]).square().sum() for n,p in body))
        item={'epoch':ep,'score':ss.tolist(),'mean':float(ss.mean()),'seconds':time.time()-start,'anchor_squared':anchor}
        history.append(item)
        saved={'cfg':ck['cfg'],'dscale':ck['dscale'],'sd':model.state_dict(),'history':history,'manifest':meta}
        torch.save(saved,work/f'epoch{ep}.pt');np.save(work/f'epoch{ep}_v1_moments.npy',stats)
        if item['mean']>best:
            best=item['mean'];chosen={'epoch':ep,'source':str(work/f'epoch{ep}.pt'),'mean':best}
        (work/'history.json').write_text(json.dumps(history,indent=2)+'\n')
        print(json.dumps({'completed':item,'lambda':lam,'seed':seed}),flush=True)
    (work/'selection.json').write_text(json.dumps(chosen,indent=2)+'\n')
    print(json.dumps({'done':lam,'seed':seed,'selection':chosen,'peak_bytes':torch.cuda.max_memory_allocated(),'seconds':time.time()-start}),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('phase',choices=['prepare','train']);ap.add_argument('--lam',type=float,default=0.);ap.add_argument('--seed',type=int,default=SEED)
    a=ap.parse_args()
    if a.phase=='prepare': print(json.dumps(prepare(),indent=2))
    else: train(a.lam,a.seed)
