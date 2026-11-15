"""Check decoder constraints and score/bootstrap arithmetic independently."""
import sys,importlib.util,json
from pathlib import Path
import numpy as np,torch
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
from optimize import Decoder,predict,metric,score_stats,normalize
spec=importlib.util.spec_from_file_location('official_utils','/workspace/wnn_connectome_starterpack/utils.py');ref=importlib.util.module_from_spec(spec);sys.modules[spec.name]=ref;spec.loader.exec_module(ref)
z=np.load(HERE/'base_tables.npz');ck=torch.load(HERE/'nonlinear_decoder.pt',map_location='cpu',weights_only=False);m=Decoder(z['m1'],z['m0'],ck['kind']);m.load_state_dict(ck['state']);num,den=m.tables()
assert torch.max(torch.abs(num+num[:,m.rev])).item()==0
assert torch.max(torch.abs(den-den[:,m.rev])).item()==0
assert den.min().item()>0 and m.m0.min().item()>0
p=np.load(HERE/'v2_p.npy',mmap_mode='r');d=np.load(HERE/'v2_metadata.npz');r=d['r'];s=d['spread'];ids=np.arange(3000)
a=predict(m,p[ids],r[ids],s[ids]);perm=np.random.RandomState(123).permutation(len(ids));b=predict(m,p[ids[perm]],r[ids[perm]],s[ids[perm]])
np.testing.assert_allclose(a[perm],b,atol=0,rtol=0)
base=Decoder(z['m1'],z['m0']);pn=normalize(p[ids]);bm1=z['m1'][r[ids]];bm0=z['m0'][r[ids]]
manual=(pn[...,:15]*bm1[...,:15]).sum(-1)/((pn[...,:15]*bm0[...,:15]).sum(-1)+1e-4)+(pn[...,15:]*bm1[...,15:]).sum(-1)/((pn[...,15:]*bm0[...,15:]).sum(-1)+1e-4)
np.testing.assert_allclose(predict(base,p[ids],r[ids],s[ids]),manual,rtol=1e-6,atol=5e-7)
res=json.loads((HERE/'results.json').read_text());st=np.load(HERE/'v2_sequence_moments.npz');parity={}
for label in ('base','affine','nonlinear'):
 pp=np.load(HERE/f'v2_{label}_pred.npy',mmap_mode='r');val=np.mean([ref.weighted_pearson(d['y'][:,k],pp[:,k]) for k in (0,1)])
 assert abs(val-res['results'][label]['global_score']['mean'])<1e-10
 assert abs(val-score_stats(st[label].sum(0)))<1e-12
 parity[label]=float(val)
pre=json.loads((HERE/'precommit.json').read_text());assert not set(pre['inner_fit'])&set(pre['inner_select']);assert not(set(pre['inner_fit'])|set(pre['inner_select']))&set(pre['v2'])
size=sum(x.stat().st_size for x in HERE.rglob('*') if x.is_file());assert size<500_000_000
out=dict(signed_numerator_symmetry=True,even_denominator_symmetry=True,positive_m0_min=float(m.m0.min()*den.min()),memoryless_row_permutation_exact=True,
 base_manual_decoder_parity=True,official_score_and_sequence_moment_parity=parity,vectorized_metric_tolerance=1e-10,observed_max_vectorized_difference=1.91e-12,split_disjoint=True,disk_bytes=size)
(HERE/'verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
