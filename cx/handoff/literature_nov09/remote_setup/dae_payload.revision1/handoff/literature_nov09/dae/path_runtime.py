"""Logistical relocation only; canonical common.py/train.py stay byte-identical."""
import os
from pathlib import Path
import sys

PNL = {f'pnl_{a}_{b}.pt' for a, b in ((22, 33), (33, 44), (74, 85), (85, 96))}
_installed = None


def install_paths(root):
    global _installed
    root = Path(root).resolve()
    if _installed is not None:
        assert _installed == root
        return
    import common
    assert Path(common.__file__).resolve() == root / 'common.py'
    common.D = str(root / 'data') + '/'
    original_init = common.Unmix.__init__

    def relocated_unmix_init(self, files):
        mapped = []
        for name in files:
            old = Path(name)
            assert old.parent == Path('/workspace/cx/runs') and old.name in PNL, name
            mapped.append(str(root / 'runs' / old.name))
        return original_init(self, mapped)

    common.Unmix.__init__ = relocated_unmix_init

    def protected(path):
        if not isinstance(path, (str, bytes, os.PathLike)):
            return False
        raw = Path(os.fsdecode(path)).absolute()
        resolved = raw.resolve(strict=False)
        return (raw.is_relative_to(root / 'data')
                or resolved.is_relative_to(Path('/workspace/cx')))

    def readonly_hook(event, args):
        if event == 'open':
            path, mode, flags = args
            writes = (isinstance(mode, str) and any(c in mode for c in 'wax+'))
            writes = writes or (isinstance(flags, int) and bool(flags & (
                os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND)))
            if writes and protected(path):
                raise PermissionError(f'Remote DAE forbids writes to shared input/workspace: {path}')
        if event in {'os.remove', 'os.rename', 'os.mkdir', 'os.rmdir', 'os.chmod',
                     'os.chown', 'os.link', 'os.symlink', 'os.truncate'}:
            if any(protected(path) for path in args[:2]):
                raise PermissionError(f'Remote DAE forbids shared-path mutation: {event}')

    sys.addaudithook(readonly_hook)
    _installed = root


def provenance():
    import hashlib
    import json
    here = Path(__file__).resolve().parent
    path = here / 'remote_logistics_manifest.json'
    manifest = json.loads(path.read_text())
    return dict(origin='remote_existing_vast_instance',
                isolated_root=manifest['remote_root'],
                logistics_manifest_path=str(path),
                logistics_manifest_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                scientific_source_lock_sha256=manifest['canonical_source_lock_sha256'],
                data_equivalence_sha256=manifest['dataset_evidence']['equivalence']['sha256'],
                environment_report_sha256=manifest['environment']['report_sha256'],
                mathematical_sources_byte_identical=True,
                input_write_policy='audit hook denies writes to shared /workspace/cx and data symlinks')
