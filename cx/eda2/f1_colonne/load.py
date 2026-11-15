import numpy as np, pyarrow.parquet as pq
P='/workspace/wnn_connectome_starterpack/datasets/valid.parquet'
U=np.load('/workspace/cx/data/valid_unit.npy'); REG=np.argmin(np.abs(U[:,None]-np.array([.125,.241,.469,.657])[None]),1)
def rd(g):
    t=pq.ParquetFile(P).read_row_group(int(g))
    X=np.column_stack([t.column(i).to_numpy() for i in range(4,116)]).astype(np.float64)
    Y=np.column_stack([t.column(116).to_numpy(),t.column(117).to_numpy()]); M=t.column(3).to_numpy()
    return X,Y,M
