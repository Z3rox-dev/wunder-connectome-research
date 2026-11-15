"""CPU-only API/dispatch checks for the staged fix; never imports CUDA/PyTorch."""
import ast
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
import types
import numpy as np

ROOT=Path('/workspace/cx');HERE=ROOT/'handoff/nov09_pipeline';STAGED=HERE/'amp_fix_proposal'
manifest=json.loads((HERE/'amp_fix_proposal_manifest.json').read_text())
checks=[]

def predict_source(path):
    source=path.read_text();node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='predict')
    start=min([node.lineno]+[d.lineno for d in node.decorator_list])
    return '\n'.join(source.splitlines()[start-1:node.end_lineno])+'\n'

class Tensor:
    def __init__(self,a):self.a=np.asarray(a)
    def to(self,*args,**kwargs):return self
    def float(self):return self
    def cpu(self):return self
    def numpy(self):return self.a
    def __getitem__(self,k):return Tensor(self.a[k])

class Model:
    def eval(self):return self

class Net:
    @staticmethod
    def forward(model,x,state):return Tensor(x.a[...,:2]),None

class Context:
    def __init__(self,records,enabled):self.records=records;self.enabled=enabled
    def __enter__(self):self.records.append(bool(self.enabled))
    def __exit__(self,*args):return False

def fixture(version):
    records=[]
    torch=types.ModuleType('torch')
    torch.no_grad=lambda:lambda f:f
    torch.from_numpy=Tensor
    torch.cat=lambda values,axis:Tensor(np.concatenate([v.a for v in values],axis))
    torch.bfloat16='fake_bfloat16'
    torch.autocast=lambda device_type,dtype=None,enabled=True,**kwargs:Context(records,enabled)
    common=types.ModuleType('common')
    path=HERE/'amp_fix_proposal'/('fixture_predict_'+version+'.py')
    source=predict_source(ROOT/'common.py' if version=='legacy' else STAGED/'common.py')
    path.write_text(source)
    common.__dict__.update(torch=torch,np=np,L=12,AUG=[],LOOK=[0],LAGHACK=[0],Net=Net)
    common.__file__=str(path)
    class Unmix:
        def forward(self,x,prev):return x
    common.Unmix=Unmix
    exec(compile(source,str(path),'exec'),common.__dict__)
    sys.modules['torch']=torch;sys.modules['common']=common
    helper={}
    helper_path=STAGED/'handoff/nov09_pipeline/precision.py'
    exec(compile(helper_path.read_text(),str(helper_path),'exec'),helper)
    return common,helper,records

x=np.arange(2*12*112,dtype=np.float32).reshape(2,12,112)
reference=None
for version in ('legacy','native'):
    common,helper,records=fixture(version)
    out=common.predict(Model(),x,np.array([0,1]),bs=1,dev='cpu',chunk=4)
    assert records and all(records)
    if reference is None:reference=out
    else:assert np.array_equal(reference,out)
    checks.append(version+' core default prediction dispatch remains autocast enabled')
    if version=='native':
        records.clear();common.predict(Model(),x,np.array([0]),dev='cpu',chunk=4,amp=False)
        assert records and not any(records)
        checks.append('native amp=False disables autocast')
    for mode in ('control','frontend','full'):
        for enabled in (True,False):
            os.environ['CX_EVAL_BS']='3'
            helper['install_precision'](mode,enabled)
            sig=inspect.signature(common.predict)
            assert sig.parameters['bs'].default==3 and sig.parameters['amp'].default==enabled
            records.clear();common.predict(Model(),x,np.array([0,1]),dev='cpu',chunk=4)
            assert records and all(value==enabled for value in records)
            records.clear();common.predict(Model(),x,np.array([0,1]),dev='cpu',chunk=4,amp=not enabled)
            assert records and all(value==(not enabled) for value in records)
            checks.append(version+' helper '+mode+' default amp='+str(enabled)+' and explicit override pass')

wrapper=STAGED/'handoff/nov09_pipeline/train_truefp32.py'
tree=ast.parse(wrapper.read_text())
start=next(i for i,n in enumerate(tree.body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='source' for t in n.targets))
end=next(i for i,n in enumerate(tree.body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='metadata' for t in n.targets))
transform=ast.Module(body=tree.body[start:end],type_ignores=[])
for version,path in [('legacy',ROOT/'train.py'),('native',STAGED/'train.py')]:
    for enabled in (True,False):
        ns=dict(path=path,eval_amp=enabled)
        exec(compile(transform,str(wrapper)+':transform_only','exec'),ns)
        assert ns['graph_fix_origin']==('wrapper' if version=='legacy' else 'native')
        fixed="with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False, enabled=bool(a.amp)):"
        assert ns['source'].count(fixed)==1
        assert ('if a.tick else None), amp='+str(enabled)+'); y = np.asarray(VY[idx])') in ns['source']
        compile(ns['source'],'transformed_'+version,'exec')
        checks.append(version+' train wrapper dispatch with eval amp='+str(enabled)+' passes')

for name,entry in manifest['files'].items():
    assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==entry['before_sha256']
    assert hashlib.sha256((STAGED/name).read_bytes()).hexdigest()==entry['proposed_sha256']
checks.append('all four live files unchanged; staged hashes match proposal')
result=dict(applied=False,gpu_used=False,pytorch_imported=False,checks=checks,count=len(checks),
    limitations='Uses NumPy tensors and a recording autocast stub; real GPU dtype/parity check remains due after jobs finish.')
(HERE/'amp_fix_proposal_checks.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
