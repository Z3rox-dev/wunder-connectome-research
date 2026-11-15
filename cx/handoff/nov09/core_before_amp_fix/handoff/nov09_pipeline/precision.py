"""Opt-in precision patch for the Nov 9 audit, shared by training and evaluation."""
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
    common.predict = _original_predict
    eval_bs = int(os.environ.get('CX_EVAL_BS', '64'))
    if not eval_amp or eval_bs != 64:
        source = inspect.getsource(_original_predict)
        if not eval_amp:
            old = "with torch.autocast('cuda', dtype=torch.bfloat16):"
            assert source.count(old) == 1
            source = source.replace(old, "with torch.autocast('cuda', dtype=torch.bfloat16, enabled=False):")
        if eval_bs != 64:
            assert eval_bs > 0
            source = source.replace('idx, bs=64, dev=', 'idx, bs=' + str(eval_bs) + ', dev=')
        exec(compile(source, common.__file__ + ':fp32_eval', 'exec'), common.__dict__)
