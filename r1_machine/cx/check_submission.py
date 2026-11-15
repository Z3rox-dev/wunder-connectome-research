"""Run a submission dir through the OFFICIAL step-by-step scorer on the first N validation sequences (float32 parquet),
report score, us/row, and parity vs the torch model."""
import sys, os, time, importlib.util, numpy as np, pyarrow.parquet as pq, pyarrow as pa
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
SP='/workspace/wnn_connectome_starterpack'; sys.path.insert(0,SP)
import utils
sub=sys.argv[1]; n=int(sys.argv[2]); step=int(sys.argv[3]) if len(sys.argv)>3 else 1
tmp=f'/dev/shm/valid_sub_{n}_{step}.parquet'
if not os.path.exists(tmp):
    pf=pq.ParquetFile(SP+'/datasets/valid.parquet'); w=pq.ParquetWriter(tmp,pf.schema_arrow)
    for g in range(0,n*step,step): w.write_table(pf.read_row_group(g))
    w.close()
spec=importlib.util.spec_from_file_location('solution',os.path.join(sub,'solution.py')); mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
m=mod.PredictionModel(); t=time.perf_counter(); r=utils.ScorerStepByStep(tmp).score(m); dt=time.perf_counter()-t
print({k:r[k] for k in ('t0','t1','weighted_pearson','selected_rows')}); print('us/row incl. scorer overhead: %.1f  -> full test (39.4M rows) est. %.1f min here'%(dt/(n*20000)*1e6, dt/(n*20000)*39.4e6/60))
