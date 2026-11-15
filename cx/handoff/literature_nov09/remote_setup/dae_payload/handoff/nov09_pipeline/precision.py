"""Opt-in precision overrides, compatible with legacy and AMP-fixed common.py."""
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
