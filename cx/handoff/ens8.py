# build 8-member train-only LE8T ensemble on all valid (out-of-period) -> fp32 memmap in scratch
import numpy as np
P=None
for s in (300,400,500,600,700,800,900,1000):
    z=np.load(f'/dev/shm/q_LE8T_s{s}.npz')['v'].astype(np.float32)
    P = z if P is None else P+z
P/=8
np.save('ens8_valid.npy',P.astype(np.float16))
