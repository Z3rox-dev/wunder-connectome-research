import sys; sys.path.insert(0,'.'); from load import *
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
g=int(np.flatnonzero(REG==3)[0]); X,Y,M=rd(g)
B=X[:,0:22]; uq,inv=np.unique(B,axis=0,return_inverse=True); inv=inv.ravel()
ev=X[:,110]<-5; tr=X[:,109]<-5
t0,t1=150,240; t=np.arange(t0,t1)
fig,ax=plt.subplots(3,1,figsize=(11,7),sharex=True)
ax[0].step(t,inv[t0:t1],where='post',color='k'); ax[0].set_ylabel('stato blocco prezzi i0\n(indice, 8 stati)')
for x in t[ev[t0:t1]]: ax[0].axvline(x,color='tab:red',alpha=.35)
ax[0].set_title('Tick grande: ogni cambio di quota (linea rossa, a6=-5.199) cambia il blocco prezzi,\ne la riga DOPO il blocco cambia di nuovo senza evento (eco: torna allo stato "a riposo" 5)')
ax[1].step(t,Y[t0:t1,0]/U[g],where='post',label='t0 (tick)'); ax[1].step(t,Y[t0:t1,1]/U[g],where='post',label='t1 (tick)'); ax[1].legend(); ax[1].set_ylabel('etichette')
ax[2].plot(t,X[t0:t1,109].clip(-2,None),label='a5 (tempo da ultimo trade i0)'); ax[2].plot(t,X[t0:t1,110].clip(-2,None),label='a6 (tempo da ultimo cambio quota i0)'); ax[2].plot(t,X[t0:t1,104],label='a0 (Δt dalla riga prima)',alpha=.6)
ax[2].legend(fontsize=8); ax[2].set_ylabel('valore (sentinella tagliata a -2)'); ax[2].set_xlabel('riga')
plt.tight_layout(); plt.savefig('p1_tick_grande_eco.png',dpi=110); plt.close()
# p2 timers
g2=int(np.flatnonzero(REG==1)[3]); X2,_,_=rd(g2)
s=X2[:,110]<-5; idx=np.arange(len(s)); last=np.maximum.accumulate(np.where(s,idx,-1)); ok=(~s)&(last>=0)
cs=np.cumsum(np.exp(3*X2[:,104])); v=cs-cs[np.maximum(last,0)]
a=np.round(X2[:,111],4); u=np.unique(a); k=np.searchsorted(u,a)
fig,ax=plt.subplots(1,3,figsize=(15,4.5))
ax[0].scatter(np.log(v[ok]+1e-9),X2[ok,110],s=1,alpha=.3); ax[0].set_xlabel('log Σ exp(3·a0) dall\'ultimo evento (tempo stimato)'); ax[0].set_ylabel('a6'); ax[0].set_title('a6 = tempo trascorso dall\'ultimo cambio di quota\n(a0 = Δt tra righe), Spearman ≈ .996')
ax[1].scatter(X2[:,104]+np.random.randn(len(k))*.02,k+np.random.rand(len(k))*.5,s=1,alpha=.2); ax[1].set_xlabel('a0 (Δt dalla riga precedente)'); ax[1].set_ylabel('a7 come conteggio (rango del valore)'); ax[1].set_title('a7 = righe in una finestra breve di tempo:\nsi azzera quando Δt è grande')
ax[2].plot(k[3000:3300],drawstyle='steps-post'); ax[2].set_title('a7 nel tempo: +1 a riga, cala quando passa tempo'); ax[2].set_xlabel('riga (3000–3300)')
plt.tight_layout(); plt.savefig('p2_timer_a0_a6_a7.png',dpi=110); plt.close()
# p3 marginals
A=np.load('sample_train.npy')
cols=[(0,'i0_p0 (prezzo)'),(1,'i0_p1 (prezzo)'),(22,'i0_v0 (volume)'),(48,'i0_dv0 (vol. trade)'),(104,'a0 (Δt)'),(110,'a6 (timer quota)'),(111,'a7 (conteggio)'),(106,'a2 (EMA)')]
fig,ax=plt.subplots(2,4,figsize=(15,6))
for (j,nm),a_ in zip(cols,ax.ravel()):
    c=A[:,j]; a_.hist(c,bins=200,color='tab:blue'); a_.set_title(nm); a_.set_yscale('log')
fig.suptitle('Distribuzioni (train, 300 sequenze): tutto è "gaussianizzato" per rango; ±5.199 = Φ⁻¹(1e-7) = valore minimo/massimo (es. timer a zero), volumi tagliati a ≈±2.33')
plt.tight_layout(); plt.savefig('p3_distribuzioni.png',dpi=110); plt.close()
print('ok')
