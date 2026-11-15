"""CPU-only summary of fixed-epoch V1 moments; no V2 labels or inference."""
import json
import numpy as np
from experiment import HERE, ROOT, HEAD, FT, common, sha, score, route_first99, CLF, verify_sources


def metric_total(s):
    sw, sy, sp, syy, spp, syp = np.moveaxis(s, -1, 0)
    return ((syp-sy*sp/sw)/np.sqrt(np.maximum(syy-sy*sy/sw,1e-30)*np.maximum(spp-sp*sp/sw,1e-30))).mean(-1)


def main():
    protocol = verify_sources()
    ids = np.array(protocol['tune_indices'])
    paths = {name: HERE/name/'epoch3_v1_moments.npy' for name in ['head','shared','regime']}
    paths.update(head_historical=HEAD.parent/'epoch3_v1_moments.npy', full_ft=FT.parent/'epoch3_v1_moments.npy')
    paths['l2sp_001'] = ROOT/'research_round3/finetune/lambda_0.01_s81103/epoch3_v1_moments.npy'
    stats = {name: np.load(path) for name,path in paths.items()}
    assert all(a.shape == (312,2,6) for a in stats.values())
    assert all(np.array_equal(a[...,0],stats['head'][...,0]) for a in stats.values())
    means = {name: float(score(a).mean()) for name,a in stats.items()}
    control = max(['head','head_historical'], key=lambda n: means[n])
    candidate = max(['shared','regime'], key=lambda n: means[n])
    rng = np.random.default_rng(1281103)
    counts = rng.multinomial(len(ids),np.full(len(ids),1/len(ids)),size=4000)
    boot = {n: metric_total(np.einsum('bs,stk->btk',counts,a)) for n,a in stats.items()}
    diffs = {}
    comparisons = [(n,c) for n in ['shared','regime'] for c in ['head','head_historical','full_ft','l2sp_001']]+[('regime','shared'),('head','head_historical')]
    for n,c in comparisons:
        d = boot[n]-boot[c]
        diffs[n+' - '+c] = {'delta': means[n]-means[c], 'CI95': np.quantile(d,[.025,.975]).tolist()}
    X,_ = common.load('valid')
    clf = dict(np.load(CLF))
    reg = route_first99(np.asarray(X[ids,:99],np.float32),clf)
    byreg = {str(r): {'sequences':int((reg==r).sum()),'scores':{n:score(a[reg==r]).tolist() for n,a in stats.items()}} for r in range(4)}
    result = {'split':'V1tune312','fixed_epoch':3,'scores':{n:{'mean':means[n],'targets':score(a).tolist()} for n,a in stats.items()},
              'comparisons':diffs,'by_causal_regime':byreg,'candidate':candidate,'control':control,
              'advance_threshold':.0002,'criterion_met':means[candidate]-means[control]>=.0002,
              'regime_specific_evidence':means['regime']>means['shared'],
              'beats_existing_l2sp':means[candidate]>means['l2sp_001'],
              'l2sp_comparison_status':'Additional practical comparator requested after shared result; original criterion versus head-only remains unchanged.',
              'bootstrap':'4000 paired whole-sequence draws; descriptive on selection split, conditional on fitted models',
              'v2_reads':0,'protocol_sha256':sha(HERE/'protocol.json'),
              'moment_sha256':{str(p):sha(p) for p in paths.values()},
              'runs':{n:json.loads((HERE/n/'result.json').read_text()) for n in ['head','shared','regime']}}
    (HERE/'results_v1.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'scores':means,'candidate':candidate,'control':control,'criterion_met':result['criterion_met'],'comparisons':diffs}),flush=True)


if __name__=='__main__':main()
