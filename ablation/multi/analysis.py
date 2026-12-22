import numpy as np, csv,math,itertools
from pathlib import Path
p=Path('multi')
dims=[20,40,80]
keys=['L','S','D','xi','H']
sets=[tuple(i for i in range(5) if k>>i&1) for k in range(1,32)]
names=['+'.join(keys[i] for i in s) for s in sets]
def read(d,t):
 rows=list(csv.reader(open(p/f'r{d}_{t}.csv')))
 labels=[r[0] for r in rows if r[0] not in ('null','time')]
 z=np.array([r[1:] for r in rows],float)
 assert np.isfinite(z).all() and len(z)==(61 if t<100 else 64) and rows[-1][0]=='time'
 return z[:-1] if t<100 else (z[[0,*range(54,63)]],z[1:54],labels,z[-1])
def family(s):
 for k in ['X','Uinv','U','P2','P3','loss','weak','flip','replace','linear','shift','scale','mixture','multiple']:
  if s.startswith(k):return k
def cutoff(a,alpha):
 x=a.reshape(-1,31);t=np.sort(x,0)[-int(alpha*len(x))-1];f=(alpha*len(x)-(x>t).sum(0))/(x==t).sum(0)
 return t,f
def hit(x,t,f):return (x>t)+(x==t)*f
def get(d):
 ca=np.vstack([read(d,i) for i in range(100)])
 data=[read(d,i) for i in range(100,500)]
 assert all(v[2]==data[0][2] for v in data)
 return ca,*[np.stack([v[j] for v in data]) for j in (0,1,3)],data[0][2]
def scores(ca,neg,pos,alpha):
 cal=[];a=[];b=[];qs=[]
 for s in sets:
  w=np.array([.4,.15,.15,.15,.15])[list(s)];w/=w.sum()
  q=np.array([np.quantile(ca[:,j],1-alpha*u,method='higher') for j,u in zip(s,w)])
  assert min(q)>0
  qs.append(q)
  for res,x in zip([cal,a,b],[ca,neg,pos]):res.append((x[...,list(s)]/q).max(-1))
 return np.stack(cal,-1),np.stack(a,-1),np.stack(b,-1),qs
def writer(name,header):
 f=open(p/(name+'.csv'),'w',newline='');w=csv.writer(f);w.writerow(header.split());handles.append(f);return w
handles=[]
rank=writer('ranking','split alpha mode config macroF1 worst_regret hiddenF1 FA FAmax lower_vs_best eligible')
details=writer('cases','split alpha mode d case family config recall FA F1')
sh=writer('shapley','family L S D xi H')
tim=writer('times','d pairs_ref_ms L_ref_ms pairs_chunk_ms L_chunk_ms')
par=writer('cutoffs','d alpha config lambda tie q')
raw=[get(d) for d in dims];labels=raw[0][-1];assert len(set(labels))==53
for d,v in zip(dims,raw):tim.writerow([d,*np.median(v[3][:,:4],0)])
fam=np.array([family(l) for l in labels]);families=list(dict.fromkeys(fam));assert len(families)==14
W=np.stack([(fam==f)/sum(fam==f) for f in families])
def aggregate(r,fa):
 F=2*r/(1+r+fa[...,None,:])
 A=W@F.mean(-3)
 return F,A
def shapley(A):
 for label,values in zip(families+['ALL'],np.vstack([A,A.mean(0)])):
  v=np.r_[0,values];out=[]
  for i in range(5):
   out.append(sum((v[b+(1<<i)]-v[b])/(5*math.comb(4,bin(b).count("1"))) for b in range(32) if not b>>i&1))
  assert abs(sum(out)-v[-1])<1e-8
  sh.writerow([label,*out])
for alpha in [.01,.005,.02]:
 sc=[scores(*v[:3],alpha) for v in raw]
 for d,(ca,_,_,qs) in zip(dims,sc):
  t,g=cutoff(ca,alpha)
  for i,n in enumerate(names):par.writerow([d,alpha,n,t[i],g[i],'/'.join(map(str,qs[i]))])
 for split,sl in [('val',slice(0,200)),('test',slice(200,400))]:
  for mode in ['fixed','matched']:
   P=[];N=[]
   for ca,a,b,_ in sc:
    t,g=cutoff(ca if mode=='fixed' else a[sl],alpha)
    P.append(hit(b[sl],t,g));N.append(hit(a[sl],t,g).mean(1))
   P=np.array(P);N=np.array(N);fa=N.mean(1);r=P.mean(1)
   F,A=aggregate(r,fa);avg=A.mean(0);reg=(F.max(-1,keepdims=True)-F).max((0,1))
   best=avg.argmax();lower=np.full(31,np.nan)
   if mode=='fixed' and alpha==.01:
    rng=np.random.default_rng(998 if split=='val' else 999)
    boot=[]
    for _ in range(20):
     weights=rng.multinomial(200,[1/200]*200,(3,100))/200
     rp=(weights@P.reshape(3,200,-1)).reshape(3,100,53,31).transpose(1,0,2,3)
     fn=(weights@N).transpose(1,0,2)
     boot.append(aggregate(rp,fn)[1].mean(1))
    u=np.vstack(boot);lower=np.quantile(u-u[:,[best]],.05,axis=0)
    np.save(p/(split+'_boot.npy'),u)
    if split=='test':shapley(A)
   order=np.argsort(-avg)
   for i in order:
    eligible=bool(avg[i]>=avg[best]-.01 and reg[i]<=reg.min()+.03 and fa[:,i].max()<=alpha*1.5 and lower[i]>=-.01) if np.isfinite(lower[i]) else ''
    rank.writerow([split,alpha,mode,names[i],avg[i],reg[i],A[:9,i].mean(),fa[:,i].mean(),fa[:,i].max(),lower[i],eligible])
    for j,d in enumerate(dims):
     for k,l in enumerate(labels):details.writerow([split,alpha,mode,d,l,fam[k],names[i],r[j,k,i],fa[j,i],F[j,k,i]])
   print(split,alpha,mode,[(names[i],round(avg[i],4),round(reg[i],3),round(fa[:,i].mean(),4)) for i in order[:3]],'minimax',names[reg.argmin()])
for h in handles:h.close()
