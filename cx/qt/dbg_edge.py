import numpy as np, sys
sys.argv=['x','120','1','600']
exec(open('stepA3.py').read().split("if __name__ == '__main__':")[0])
from collections import Counter
NP=4
def w2(k):
    global idx
    full=idx; res=[]
    for s in full[k::4]:
        idx=np.array([s]); E,_,_=work(0); 
        if len(E): res.append(np.column_stack([E, np.full(len(E), rv[s]), np.full(len(E), s)]))
    idx=full
    return np.concatenate(res) if res else np.zeros((0,6))
if __name__=='__main__':
    NP_=4
    globals()['NP']=1
    with Pool(4) as p: R=np.concatenate(p.map(w2, range(4)))
    sw=R[:,1]>R[:,2]; R[sw]=np.column_stack([R[sw,0],R[sw,2],R[sw,1],-R[sw,3],R[sw,4],R[sw,5]])
    np.save('dbg_E.npy',R)
    for c,b1,b2 in ((0,96,97),(0,97,98),(0,95,96),(4,96,97),(11,95,96)):
        m=(R[:,0]==c)&(R[:,1]==b1)&(R[:,2]==b2); v=np.round(R[m,3],3)
        print('col',ALLC[c],'edge',b1,b2,'samples',m.sum(),'values:',Counter(v).most_common(6))
        for val,_ in Counter(v).most_common(3):
            mm=m.copy(); mm[m]=(v==val); print('    value',val,'regimes',Counter(R[mm,4].astype(int)).most_common(),'n sequences',len(np.unique(R[mm,5])))
