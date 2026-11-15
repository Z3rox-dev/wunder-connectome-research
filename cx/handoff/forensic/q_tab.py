import numpy as np
d=np.load('maskfeat.npz'); Ff,M,R,Fc=d['Ff'],d['M'],d['R'],d['Fc']
# Ff: log1p(until E, until TR, until p, until P), |y0|,|y1|, y0==0,y1==0, log1p(until ychange)
for r in range(4):
    c=R==r; m=M[c]; ay=Ff[c,4]+Ff[c,5]; ne=np.expm1(Ff[c,0]); ls=np.expm1(Fc[c,42])  # since(E) col index?
    print('reg',r,'P(m)=%.3f'%m.mean())
    q=np.r_[np.quantile(ay,[0,.2,.4,.6,.8]),1e9]
    print('  P(m | |y0|+|y1| quintile):',' '.join('%.3f'%m[(ay>=q[i])&(ay<q[i+1])].mean() for i in range(5)), 'quint edges',np.round(q,2))
    print('  P(m | y0==0&y1==0) %.3f  else %.3f'%(m[(Ff[c,6]>0)&(Ff[c,7]>0)].mean(), m[~((Ff[c,6]>0)&(Ff[c,7]>0))].mean()))
