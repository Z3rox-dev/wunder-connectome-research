from pathlib import Path
import importlib.metadata as md
from packaging.requirements import Requirement
import json,sys,hashlib,os
ROOT=Path('/venv/main'); OUT=Path(__file__).resolve().parent
names={'torch','numpy','scipy','pip','packaging'}
names.update(d.metadata['Name'] for d in md.distributions() if d.metadata['Name'].startswith(('nvidia-','cuda-')))
checked=set()
while names-checked:
 name=sorted(names-checked)[0];checked.add(name)
 for raw in md.requires(name) or []:
  r=Requirement(raw)
  if r.marker is None or r.marker.evaluate({'extra':''}):names.add(r.name)
packages={d.metadata['Name']:d.version for name in sorted(names) for d in [md.distribution(name)]}
paths=set()
for name in names:
 d=md.distribution(name)
 # Legacy egg-info SOURCES can omit its own metadata; preserve metadata explicitly.
 meta_path=Path(d._path)
 for meta_file in meta_path.rglob('*'):
  if meta_file.is_file() or meta_file.is_symlink():paths.add(meta_file)
 for f in d.files or []:
  full=Path(os.path.abspath(d.locate_file(f)))
  if not full.is_relative_to(ROOT):raise RuntimeError(str(full))
  if full.is_file() or full.is_symlink(): paths.add(full)
pth=ROOT/'lib/python3.12/site-packages/distutils-precedence.pth'
if pth.exists():paths.add(pth)
# Interpreter, its complete standard library excluding third-party packages, and native runtime support.
for path in (ROOT/'lib/python3.12').rglob('*'):
 if 'site-packages' not in path.parts and (path.is_file() or path.is_symlink()):paths.add(path)
for path in (ROOT/'lib').glob('*.so*'):
 if path.is_file() or path.is_symlink(): paths.add(path)
for path in (ROOT/'include/python3.12').rglob('*'):
 if path.is_file() or path.is_symlink():paths.add(path)
for name in ['python','python3','python3.12']:
 path=ROOT/'bin'/name
 if path.exists():paths.add(path)
# Bytecode may contain install paths and is safely regenerated; don't clone it.
paths={p for p in paths if '__pycache__' not in p.parts and p.suffix not in ('.pyc','.pyo')}
records=[]
for path in sorted(paths):
 rel=str(path.relative_to(ROOT));rec={'path':rel}
 if path.is_symlink():rec['symlink']=os.readlink(path)
 else:
  digest=hashlib.sha256()
  with path.open('rb') as f:
   for block in iter(lambda:f.read(1<<20),b''):digest.update(block)
  rec.update(bytes=path.stat().st_size,sha256=digest.hexdigest())
 records.append(rec)
(OUT/'clone_files.txt').write_text(''.join(r['path']+'\n' for r in records))
manifest={'python':sys.version,'source_prefix':str(ROOT),'remote_prefix':'/workspace/cx_lit_dae_nov09_env','packages':packages,'files':records,'file_count':len(records),'regular_bytes':sum(r.get('bytes',0) for r in records)}
(OUT/'clone_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(json.dumps({k:v for k,v in manifest.items() if k!='files'},indent=2))
