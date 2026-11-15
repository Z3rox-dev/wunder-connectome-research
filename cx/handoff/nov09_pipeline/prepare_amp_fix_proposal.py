"""Write a reviewable AMP fix proposal without changing any live source file."""
import difflib
import hashlib
import json
from pathlib import Path

ROOT=Path('/workspace/cx')
HERE=ROOT/'handoff/nov09_pipeline'
STAGED=HERE/'amp_fix_proposal'
FILES=['train.py','common.py','handoff/nov09_pipeline/precision.py',
       'handoff/nov09_pipeline/train_truefp32.py']
old={name:(ROOT/name).read_text() for name in FILES}
new=dict(old)

graph_old="with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):"
graph_new="with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False, enabled=bool(a.amp)):"
assert new['train.py'].count(graph_old)==1
new['train.py']=new['train.py'].replace(graph_old,graph_new)
eval_old='if a.tick else None)); y = np.asarray(VY[idx]); m = np.asarray(VM[idx])'
eval_new='if a.tick else None), amp=bool(a.amp)); y = np.asarray(VY[idx]); m = np.asarray(VM[idx])'
assert new['train.py'].count(eval_old)==1
new['train.py']=new['train.py'].replace(eval_old,eval_new)

sig_old="def predict(model, X, idx, bs=64, dev='cuda', chunk=5000, ridx=None):"
sig_new="def predict(model, X, idx, bs=64, dev='cuda', chunk=5000, ridx=None, amp=True):"
assert new['common.py'].count(sig_old)==1
new['common.py']=new['common.py'].replace(sig_old,sig_new)
cast_old="with torch.autocast('cuda', dtype=torch.bfloat16):"
cast_new="with torch.autocast('cuda', dtype=torch.bfloat16, enabled=bool(amp)):"
prefix,predict_source=new['common.py'].split(sig_new,1)
assert predict_source.count(cast_old)==1
new['common.py']=prefix+sig_new+predict_source.replace(cast_old,cast_new)

new['handoff/nov09_pipeline/precision.py']='''"""Opt-in precision overrides, compatible with legacy and AMP-fixed common.py."""
import inspect
import os
import torch
import common

_original_unmix = common.Unmix.forward
_original_predict = common.predict

def unmix_fp32(self, x, prev):
    with torch.autocast('cuda', enabled=False):
        return _original_unmix(self, x.float(), prev.float())

def install_precision(mode='frontend', eval_amp=True):
    assert mode in ('frontend', 'full', 'control')
    common.Unmix.forward = unmix_fp32 if mode == 'frontend' else _original_unmix
    eval_bs = int(os.environ.get('CX_EVAL_BS', '64'))
    assert eval_bs > 0
    source = inspect.getsource(_original_predict)
    legacy = "def predict(model, X, idx, bs=64, dev='cuda', chunk=5000, ridx=None):"
    native = "def predict(model, X, idx, bs=64, dev='cuda', chunk=5000, ridx=None, amp=True):"
    assert (source.count(legacy), source.count(native)) in ((1, 0), (0, 1))
    header = native.replace('bs=64', 'bs=' + str(eval_bs)).replace('amp=True', 'amp=' + str(bool(eval_amp)))
    source = source.replace(legacy if legacy in source else native, header)
    old = "with torch.autocast('cuda', dtype=torch.bfloat16):"
    fixed = "with torch.autocast('cuda', dtype=torch.bfloat16, enabled=bool(amp)):"
    assert (source.count(old), source.count(fixed)) in ((1, 0), (0, 1))
    source = source.replace(old, fixed)
    # Both core versions now expose an optional amp keyword. Explicit caller
    # values remain effective; eval_amp determines only this helper's default.
    exec(compile(source, common.__file__ + ':precision_override', 'exec'), common.__dict__)
'''

wrapper='handoff/nov09_pipeline/train_truefp32.py'
old_block='''old = "with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):"
assert source.count(old) == 1, 'GraphStep changed; review the replacement before running.'
source = source.replace(old, "with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False, enabled=bool(a.amp)):")
'''
new_block='''old = "with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):"
fixed = "with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False, enabled=bool(a.amp)):"
assert (source.count(old), source.count(fixed)) in ((1, 0), (0, 1)), 'GraphStep changed; review the precision override.'
graph_fix_origin = 'wrapper' if old in source else 'native'
source = source.replace(old, fixed)
# Keep CX_EVAL_AMP authoritative even when native train.evaluate explicitly
# passes the training AMP flag. precision.install_precision supports this
# keyword on both the legacy and fixed common.predict implementations.
legacy_eval = 'if a.tick else None)); y = np.asarray(VY[idx]); m = np.asarray(VM[idx])'
native_eval = 'if a.tick else None), amp=bool(a.amp)); y = np.asarray(VY[idx]); m = np.asarray(VM[idx])'
assert (source.count(legacy_eval), source.count(native_eval)) in ((1, 0), (0, 1))
override_eval = 'if a.tick else None), amp=' + str(eval_amp) + '); y = np.asarray(VY[idx]); m = np.asarray(VM[idx])'
source = source.replace(legacy_eval if legacy_eval in source else native_eval, override_eval)
'''
assert new[wrapper].count(old_block)==1
new[wrapper]=new[wrapper].replace(old_block,new_block)
new[wrapper]=new[wrapper].replace('graph_respects_amp=True)',
                                 'graph_respects_amp=True, graph_fix_origin=graph_fix_origin)')

patch=[];manifest={}
for name in FILES:
    compile(new[name],name,'exec')
    dest=STAGED/name;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_text(new[name])
    patch.extend(difflib.unified_diff(old[name].splitlines(True),new[name].splitlines(True),
        fromfile='a/'+name,tofile='b/'+name))
    manifest[name]=dict(before_sha256=hashlib.sha256(old[name].encode()).hexdigest(),
        proposed_sha256=hashlib.sha256(new[name].encode()).hexdigest())
(HERE/'amp_fix_proposed.diff').write_text(''.join(patch))
(HERE/'amp_fix_proposal_manifest.json').write_text(json.dumps(dict(applied=False,files=manifest),indent=2)+'\n')
assert all((ROOT/name).read_text()==old[name] for name in FILES), 'A live file changed during proposal generation.'
print(json.dumps(dict(applied=False,proposal=str(HERE/'amp_fix_proposed.diff'),files=len(FILES)),indent=2))
