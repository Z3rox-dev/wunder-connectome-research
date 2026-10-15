import sys, time, numpy as np, os
os.environ['OMP_NUM_THREADS']='1'; os.environ['OPENBLAS_NUM_THREADS']='1'; os.environ['MKL_NUM_THREADS']='1'
sys.path.insert(0,'/workspace/wnn_connectome_starterpack'); sys.path.insert(0,'/workspace/wnn_connectome_starterpack/baseline')
from utils import DataPoint
X=np.load('/workspace/cx/data/valid_x.npy',mmap_mode='r')[:3].astype(np.float32)
def run(model,n=3):
    t=time.perf_counter()
    for s in range(n):
        f=X[s]
        for step in range(20000):
            model.predict(DataPoint(s,step,step>=99,f[step]))
    return (time.perf_counter()-t)/(n*20000)*1e6
class Null:
    def predict(self,d):
        if not d.need_prediction: return None
        return np.zeros(2,np.float32)
print('harness+null us/row',run(Null()))
import solution; os.chdir('/workspace/wnn_connectome_starterpack/baseline')
print('baseline us/row',run(solution.PredictionModel()))
# numpy matvec costs
for (o,i) in [(384,240),(768,480),(576,304),(1152,600)]:
    W=np.random.randn(o,i).astype(np.float32); v=np.random.randn(i).astype(np.float32); out=np.empty(o,np.float32)
    t=time.perf_counter()
    for _ in range(20000): np.dot(W,v,out=out)
    print(o,i,'matvec us',(time.perf_counter()-t)/20000*1e6, 'MACs',o*i)
np.show_config()
