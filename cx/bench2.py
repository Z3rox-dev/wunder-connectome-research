import os, sys, time, numpy as np
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import onnxruntime as ort
sys.path.insert(0,'/workspace/wnn_connectome_starterpack'); from utils import DataPoint
X=np.load('/workspace/cx/data/valid_x.npy',mmap_mode='r')[:2].astype(np.float32)
class M:
    def __init__(s,path,iob=False):
        o=ort.SessionOptions(); o.intra_op_num_threads=1; o.inter_op_num_threads=1; o.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL
        o.add_session_config_entry("session.intra_op.allow_spinning","0")
        s.sess=ort.InferenceSession(path,o,providers=['CPUExecutionProvider']); s.n=s.sess.get_inputs()[1].shape[0]; s.seq=None
        s.run=s.sess.run
    def predict(s,d):
        if d.seq_ix!=s.seq:
            s.seq=d.seq_ix; s.st=np.zeros(s.n,np.float32); s.st[:112]=d.state
        y,s.st=s.run(None,{'x':d.state,'s':s.st})
        return y if d.need_prediction else None
def run(model,n=2):
    t=time.perf_counter()
    for q in range(n):
        f=X[q]
        for step in range(20000): model.predict(DataPoint(q,step,step>=99,f[step]))
    return (time.perf_counter()-t)/(n*20000)*1e6
for p in sys.argv[1:]: print(p,'us/row',round(run(M(p)),2),flush=True)
