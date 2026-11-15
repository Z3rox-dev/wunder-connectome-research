from pathlib import Path
import os,sys,json,hashlib,datetime,platform,importlib.metadata as md
ROOT=Path('/workspace/cx_lit_dae_nov09_env')
manifest=json.loads((ROOT/'provenance/clone_manifest.json').read_text())
errors=[]
for rec in manifest['files']:
 p=ROOT/rec['path']
 if 'symlink'in rec:
  if not p.is_symlink() or os.readlink(p)!=rec['symlink']:errors.append([rec['path'],'symlink'])
 else:
  h=hashlib.sha256()
  try:
   with p.open('rb') as f:
    for b in iter(lambda:f.read(1<<20),b''):h.update(b)
   if h.hexdigest()!=rec['sha256']:errors.append([rec['path'],'sha256'])
  except Exception as e:errors.append([rec['path'],repr(e)])
versions={name:md.version(name)for name in manifest['packages']}
assert versions==manifest['packages'],(versions,manifest['packages'])
assert not errors,errors
assert Path(sys.prefix)==ROOT,(sys.prefix,ROOT)
assert not any(x.startswith(('/venv/main','/opt/conda')) for x in sys.path),sys.path
import numpy as np,scipy,scipy.linalg,torch,triton,ssl
assert not torch.cuda.is_initialized()
x=torch.tensor([[1.,2.],[3.,4.]],dtype=torch.float64)
assert torch.equal(x@x,torch.tensor([[7.,10.],[15.,22.]],dtype=torch.float64))
assert np.allclose(scipy.linalg.solve(np.array([[2.,0.],[0.,4.]]),np.array([4.,8.])),[2.,2.])
assert not torch.cuda.is_initialized()
result={'status':'PASS','required_environment':{'PYTHONNOUSERSITE':'1','LD_LIBRARY_PATH':str(ROOT/'lib')},'verified_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'prefix':sys.prefix,'python':sys.version,'platform':platform.platform(),'packages':versions,'torch_cuda_runtime':torch.version.cuda,'cuda_initialized':torch.cuda.is_initialized(),'matched_files':len(manifest['files']),'matched_regular_bytes':manifest['regular_bytes'],'clone_manifest_sha256':hashlib.sha256((ROOT/'provenance/clone_manifest.json').read_bytes()).hexdigest(),'sys_path':sys.path,'cpu_import_and_ops':'PASS','gpu_test':'NOT RUN','ssl':ssl.OPENSSL_VERSION}
(ROOT/'provenance/verified_environment.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
