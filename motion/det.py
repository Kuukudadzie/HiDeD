from pathlib import Path
import numpy as np,csv,datetime as dt
import matplotlib.pyplot as plt
def rank(x):
 u,inv,n=np.unique(x,return_inverse=True,return_counts=True)
 return (np.cumsum(n)-(n-1)/2)[inv]
def stats(X):
 x,y=X.T;m=len(x);a,b=rank(x),rank(y)
 def xi(x,y):
  o=np.argsort(x,kind='stable')
  r=np.searchsorted(np.sort(y),y[o],'right')
  h=m-np.searchsorted(np.sort(y),y,'left')
  return 0 if np.ptp(y)==0 else 1-m*np.abs(np.diff(r)).sum()/(2*(h*(m-h)).sum())
 # Hoeffding D with midrank adjustments
 dx=x[:,None]-x;dy=y[:,None]-y
 q=.75+np.sum(((dx>0)+.5*(dx==0))*((dy>0)+.5*(dy==0)),axis=1)
 d1=((q-1)*(q-2)).sum()
 d2=((a-1)*(a-2)*(b-1)*(b-2)).sum()
 d3=((a-2)*(b-2)*(q-1)).sum()
 D=30*((m-2)*(m-3)*d1+d2-2*(m-2)*d3)/np.prod(np.arange(m-4,m+1,dtype=float))
 h=np.bincount((4*a/(m+1)).astype(int)*4+(4*b/(m+1)).astype(int),minlength=16)
 return np.array([np.corrcoef(a,b)[0,1],D,max(xi(x,y),xi(y,x)),np.corrcoef(x,y)[0,1]]),h

rng=np.random.default_rng(20261212)
def grid(h,g):
 k=h.sum()/g.sum()
 return ((k*g-h)**2/(k*np.maximum(h+g,1))).sum()
def views(x):
 return np.column_stack((x,x.sum(1),x[:,0]-x[:,1]))
def effect(a,b):
 best=0
 for u,v in zip(a.T,b.T):
  m=np.median(u)
  for c,d in [(u,v),(abs(u-m),abs(v-m))]:
   z=np.sort(c)
   best=max(best,abs((np.searchsorted(z,d)+np.searchsorted(z,d,'right')).mean()/len(z)-1))
 return best
def compute(R,days):
 N=len(R);n=N//3
 r,h=stats(R)
 scale=np.diff(np.percentile(R,[25,75],axis=0),axis=0)
 def norm(x):return (x-np.median(R,0))/np.where(scale>0,scale,R.std(0))
 A=views(norm(R))
 idx=rng.random((500,N)).argsort(axis=1)
 i,j=np.sort(idx[:,:n],1),np.sort(idx[:,n:],1)
 null=np.zeros(500)
 for col in A.T:
  u,v=col[j],col[i];m=np.median(u,1)[:,None]
  for c,d in [(u,v),(abs(u-m),abs(v-m))]:
   delta=d[:,:,None]-c[:,None,:]
   null=np.maximum(null,abs(np.sign(delta).mean((1,2))))
 s=[]
 for a,b in zip(i[:50],j[:50]):
  t,g=stats(R[a]);s.append([t[1],t[2],grid(stats(R[b])[1],g)])
 center=np.mean(s,0);center[0]=r[1];sd=np.std(s,0,ddof=1)
 for X in days:
  x,g=stats(X);B=views(norm(X))
  L=-np.log((1+(null>=effect(A,B)-1e-12).sum())/501)
  D,I,H=([x[1],x[2],grid(h,g)]-center)/sd
  KS=0
  for a,b in zip(A.T[:2],B.T[:2]):
   z=np.unique(np.r_[a,b])
   KS=max(KS,np.max(abs(np.searchsorted(np.sort(a),z,'right')/N-np.searchsorted(np.sort(b),z,'right')/n)))
  Z=np.vstack([A[:,:2],B[:,:2]])
  dist=np.linalg.norm(Z[:,None]-Z,axis=2)
  def diff(K):return K[:N,:N].mean()+K[N:,N:].mean()-2*K[:N,N:].mean()
  yield [L,abs(x[0]-r[0]),abs(D),abs(I),H,abs(x[3]-r[3]),KS,diff(np.exp(-.5*(dist/np.median(dist))**2)),-diff(dist)]
names=['L','Spearman','D','xi','H','Pearson','KS','MMD','Energy','LHRD-Dep']
