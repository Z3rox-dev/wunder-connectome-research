import numpy as np, sys, lightgbm as lgb
from harness import *
d=np.load(sys.argv[1]); X,Y,P,S,R,names=d['X'],d['Y'],d['P'].astype(np.float32),d['S'],d['R'],list(d['names'])
sp=splits(); inv1=np.isin(S,sp['v1']); inv2=np.isin(S,sp['v2'])
print(fmt('raw ALL',Y,P,R)); 
H={'V1->V2':(inv1,inv2),'V2->V1':(inv2,inv1)}
groups=[[]]+[[n] for n in names]+[names]
if len(sys.argv)>2: groups=[[]]+[[n] for n in sys.argv[2].split(',')]+[sys.argv[2].split(',')]
res={}
for hn,(f,e) in H.items():
    print(fmt(hn+' raw',Y[e],P[e],R[e]),flush=True)
    for g in groups:
        ix=[names.index(n) for n in g]
        pe=linmod(X[f][:,ix],Y[f],P[f],R[f],X[e][:,ix],P[e],R[e])
        print(fmt(hn+' lin '+('+'.join(g) if len(g)<4 else 'ALL%d'%len(g)),Y[e],pe,R[e]),flush=True)
