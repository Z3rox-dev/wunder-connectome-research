"""Locked second-backbone replication: shared32 versus matched head99 only.

No rank, epoch, learning-rate or family choices from these results; no V2.
"""
import argparse
import ast
import json
import time
from pathlib import Path
import experiment as E
from experiment import np, torch, nn, common, AdapterModel, data_loss, evaluate, score, sha

HERE = E.HERE/'replica800'
SOURCE = E.ROOT/'runs/LE8TM_s800_last.pt'
HEAD_OLD = E.ROOT/'research_round3/finetune/headonly_LE8TM_s800/lambda_0_s91103/epoch3.pt'
L2 = E.ROOT/'research_round3/finetune/replica_LE8TM_s800/lambda_0.01_s91103/epoch3.pt'
SEED, BS, EPOCHS = 91103, 8, 3


def prepare():
    parent = E.verify_sources()
    prior = json.loads((E.HERE/'results_v1.json').read_text())
    assert prior['candidate'] == 'shared' and prior['criterion_met']
    assert not prior['beats_existing_l2sp']
    log = E.ROOT/'logs/LE8TM_s800.log'
    line = next(s for s in log.read_text().splitlines() if s.startswith('Namespace('))
    expr = ast.parse(line[:line.rfind(')')+1],mode='eval').body
    args = {k.arg:ast.literal_eval(k.value) for k in expr.keywords}
    fields = {'kd':0.,'vrep':0,'validonly':'','init':'','look':'','subset':''}
    assert all(args[k] == v for k,v in fields.items())
    ck = torch.load(SOURCE,map_location='cpu',weights_only=False)
    original = torch.load(E.SOURCE,map_location='cpu',weights_only=False)
    assert ck['cfg'] == original['cfg']
    for path in [HEAD_OLD,L2]:
        old = torch.load(path,map_location='cpu',weights_only=False)['manifest']
        assert old['source_sha256'] == sha(SOURCE)
        assert old['fit_indices'] == parent['fit_indices'] and old['tune_indices'] == parent['tune_indices']
    protocol = {'source':str(SOURCE),'source_sha256':sha(SOURCE), 'source_provenance':{'log':str(log),'fields':fields},
                'candidate':'shared','rank':32,'groups':1,'seed':SEED,'epochs':EPOCHS,'batch_size':BS,
                'fit_indices':parent['fit_indices'],'tune_indices':parent['tune_indices'],
                'optimizer':parent['optimizer'],'loss':parent['loss'],'warmup':parent['warmup'],
                'selection':'No selection: epoch3 fixed, only head99 and shared32; no retuning after outcome. Compare shared with head99, historical head and already fixed L2-SP.01. No new V2 authorized by this replication.',
                'reason':'700 shared gain over head-only is small and below available L2-SP.01; quantify stability on another Train-only backbone, retaining same V1 split.',
                'independence_limit':'Another source model seed on the same V1 data, not an independent data holdout. This is exploratory after historical V2 reuse.',
                'sources':{str(p):sha(p) for p in [Path(__file__),E.HERE/'experiment.py',E.HERE/'common_frozen.py',E.HERE/'protocol.json',E.HERE/'results_v1.json',E.HERE/'shared/epoch3.pt',SOURCE,HEAD_OLD,L2,log,E.CLF,E.ROOT/'linscan.py']}}
    HERE.mkdir(exist_ok=True)
    assert not (HERE/'lock.json').exists()
    (HERE/'lock.json').write_text(json.dumps(protocol,indent=2)+'\n')
    print(json.dumps({'lock':str(HERE/'lock.json'),'source':SOURCE.name,'candidate':'shared','seed':SEED}))


def check():
    p = json.loads((HERE/'lock.json').read_text())
    for name,h in p['sources'].items(): assert sha(name) == h,name
    return p


def train_one(kind):
    protocol = check()
    E.setup(); torch.manual_seed(SEED); np.random.seed(SEED)
    torch.cuda.reset_peak_memory_stats()
    work = HERE/kind; work.mkdir(exist_ok=True)
    assert not (work/'manifest.json').exists(),'No overwrite'
    fit, tune = np.array(protocol['fit_indices']),np.array(protocol['tune_indices'])
    X,Y = common.load('valid'); M = np.load(E.ROOT/'data/valid_m.npy',mmap_mode='r')
    model = AdapterModel(kind,checkpoint=SOURCE)
    params = [p for p in model.parameters() if p.requires_grad]
    meta = {**protocol,'kind':kind,'lock_sha256':sha(HERE/'lock.json'),
            'trainable_names':[n for n,p in model.named_parameters() if p.requires_grad]}
    (work/'manifest.json').write_text(json.dumps(meta,indent=2)+'\n')
    opt = torch.optim.AdamW(params,lr=2e-4,weight_decay=.01,fused=True)
    steps = EPOCHS*((len(fit)+BS-1)//BS)*20
    sched = torch.optim.lr_scheduler.OneCycleLR(opt,2e-4,total_steps=steps,pct_start=.05,final_div_factor=50)
    rng = np.random.default_rng(SEED+1); history=[]; begin=time.time()
    for ep in range(1,EPOCHS+1):
        model.train(); order=rng.permutation(fit); loss_sum=0.; nloss=0
        for b,start in enumerate(range(0,len(order),BS)):
            ix=order[start:start+BS]
            xx=torch.from_numpy(np.asarray(X[ix],np.float32)).cuda()
            yy=torch.from_numpy(np.asarray(Y[ix],np.float32)).cuda().clamp(-2,2)
            rw=torch.from_numpy(np.asarray(M[ix],np.float32)).cuda()+.1
            with torch.autocast('cuda',dtype=torch.bfloat16): _,state,_=model.begin(xx[:,:99])
            for a,z in [(99,1000)]+[(t,t+1000) for t in range(1000,20000,1000)]:
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):out,state=model(xx[:,a:z],state)
                state=common.detach(state); loss=data_loss(out,yy[:,a:z],rw[:,a:z])
                loss.backward();nn.utils.clip_grad_norm_(params,1.);opt.step();sched.step()
                loss_sum+=float(loss.detach());nloss+=1
            if b%16==0:print(json.dumps({'kind':kind,'source':800,'epoch':ep,'batch':b,'loss':loss_sum/nloss,'seconds':time.time()-begin}),flush=True)
        assert model.body_unchanged()
        stats=evaluate(model,tune,X,Y,M);ss=score(stats)
        item={'epoch':ep,'targets':ss.tolist(),'mean':float(ss.mean()),'seconds':time.time()-begin}
        history.append(item)
        np.save(work/f'epoch{ep}_v1_moments.npy',stats)
        torch.save({'cfg':model.ck['cfg'],'dscale':model.ck['dscale'],'sd':model.state_dict(),'kind':kind,
                    'history':history,'manifest':meta},work/f'epoch{ep}.pt')
        (work/'history.json').write_text(json.dumps(history,indent=2)+'\n')
        print(json.dumps({'completed':item,'kind':kind,'source':800}),flush=True)
    result={'kind':kind,'mean':history[-1]['mean'],'epoch':3,'source':800,'seconds':time.time()-begin,
            'peak_bytes':torch.cuda.max_memory_allocated(),'body_unchanged':model.body_unchanged(),
            'checkpoint_sha256':sha(work/'epoch3.pt')}
    assert all(torch.isfinite(v).all() for v in model.state_dict().values())
    (work/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)


def summarize():
    from summarize import metric_total
    p=check()
    paths={n:HERE/n/'epoch3_v1_moments.npy' for n in ['head','shared']}
    paths.update(head_historical=HEAD_OLD.parent/'epoch3_v1_moments.npy',l2sp_001=L2.parent/'epoch3_v1_moments.npy')
    stats={n:np.load(f) for n,f in paths.items()}
    assert all(a.shape==(312,2,6) for a in stats.values())
    assert all(np.array_equal(a[...,0],stats['head'][...,0]) for a in stats.values())
    means={n:float(score(a).mean()) for n,a in stats.items()}
    counts=np.random.default_rng(1281103).multinomial(312,np.full(312,1/312),size=4000)
    boot={n:metric_total(np.einsum('bs,stk->btk',counts,a)) for n,a in stats.items()}
    comp={}
    for control in ['head','head_historical','l2sp_001']:
        comp['shared - '+control]={'delta':means['shared']-means[control],'CI95':np.quantile(boot['shared']-boot[control],[.025,.975]).tolist()}
    result={'source':800,'fixed_epoch':3,'scores':{n:{'mean':means[n],'targets':score(a).tolist()} for n,a in stats.items()},
            'comparisons':comp,'beats_head':means['shared']>max(means['head'],means['head_historical']),
            'beats_l2sp':means['shared']>means['l2sp_001'],'v2_reads':0,'lock_sha256':sha(HERE/'lock.json'),
            'moment_sha256':{str(f):sha(f) for f in paths.values()},
            'note':'Fixed recipe on second source seed, same selection data. Bootstrap descriptive; no training/search variance included. No epoch/family/rank tuning and no V2.'}
    (HERE/'results_v1.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('phase',choices=['prepare','run','summary']);a=ap.parse_args()
    if a.phase=='prepare':prepare()
    elif a.phase=='run':
        train_one('head');torch.cuda.empty_cache();train_one('shared')
    else:summarize()
