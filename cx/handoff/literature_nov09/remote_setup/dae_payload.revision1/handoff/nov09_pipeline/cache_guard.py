"""Fail-closed scored-cache guard used by the Nov 9 evaluator.

Read-only scoring may retain recorded code provenance; new inference requires current code hashes.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np


def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def expected_provenance(root, name, variant, bs, chunk, offsets):
    root=Path(root)
    meta=json.loads((root/'runs'/f'{name}.precision.json').read_text())
    return dict(schema=1,name=name,variant=variant,bs=int(bs),chunk=int(chunk),
        checkpoint_sha256=fingerprint(root/'runs'/f'{name}.pt'),
        precision_mode=meta['mode'],
        eval_amp=bool(meta['eval_amp']) if variant=='own' else False,
        fastscan=True,tf32=False,input_dtype='float16',prediction_dtype='float32',
        common_sha256=fingerprint(root/'common.py'),
        precision_patch_sha256=fingerprint(root/'handoff/nov09_pipeline/precision.py'),
        offsets_sha256=hashlib.sha256(np.asarray(offsets,dtype=np.int64).tobytes()).hexdigest(),
        shape=[int(offsets[-1]),2])


def validate_cache(cache_path, expected):
    """Return a read-only memmap only if its sidecar and array match settings."""
    cache_path=Path(cache_path)
    sidecar=Path(str(cache_path)+'.provenance.json')
    if not sidecar.exists():
        raise RuntimeError(f'Cache lacks provenance: {cache_path}; preserve it and regenerate explicitly.')
    actual=json.loads(sidecar.read_text())
    differences={k:dict(expected=v,actual=actual.get(k)) for k,v in expected.items() if actual.get(k)!=v}
    if differences:
        raise RuntimeError(f'Cache settings mismatch: {cache_path}: {json.dumps(differences,sort_keys=True)}')
    array=np.load(cache_path,mmap_mode='r')
    if list(array.shape)!=expected['shape'] or str(array.dtype)!=expected['prediction_dtype']:
        raise RuntimeError(f'Cache array mismatch: {cache_path}: shape={array.shape}, dtype={array.dtype}')
    return array


def write_provenance(cache_path, expected):
    """Call after publishing a finished cache; an interrupted write fails closed."""
    sidecar=Path(str(cache_path)+'.provenance.json')
    partial=Path(str(sidecar)+'.partial')
    partial.write_text(json.dumps(expected,indent=2)+'\n')
    partial.replace(sidecar)


def self_test():
    import tempfile
    with tempfile.TemporaryDirectory() as directory:
        path=Path(directory)/'p.npy'
        np.save(path,np.zeros((3,2),np.float32))
        expected=dict(bs=4,chunk=1000,shape=[3,2],prediction_dtype='float32')
        try:validate_cache(path,expected)
        except RuntimeError:pass
        else:raise AssertionError('Missing provenance was accepted')
        write_provenance(path,expected)
        assert validate_cache(path,expected).shape==(3,2)
        for changed in (dict(bs=8),dict(chunk=5000)):
            bad={**expected,**changed}
            try:validate_cache(path,bad)
            except RuntimeError:pass
            else:raise AssertionError('Mismatching settings were accepted')
        np.save(path,np.zeros((3,2),np.float16))
        try:validate_cache(path,expected)
        except RuntimeError:pass
        else:raise AssertionError('Wrong dtype was accepted')
    print('CACHE_GUARD_SELF_TEST_OK')


if __name__=='__main__':self_test()
