from measure import *
from report import auc,file
import matplotlib.pyplot as plt
out=file('within','person mode method AUC TP FP threshold')
f=file('within_windows','person segment rho DepRaw DepRank')
x=np.load(p/'X2.npy')[:,1]
scores=[]
for mode in ['raw','rank']:
 z=[]
 for i,a in enumerate(x):
  if mode=='rank':a=ranks(a)/126
  det.rng=np.random.default_rng(907+i)
  z.append(list(compute(a[:3].reshape(-1,2),a[3:])))
 v=np.array(z)
 cal=v[:4,:21].reshape(-1,9)
 q=np.array([np.quantile(cal[:,j],1-.1*w,method='higher') for j,w in enumerate([.4]+[.15]*4)])
 assert min(q)>0
 v=np.concatenate([v,(v[:,:,:5]/q).max(2,keepdims=True)],2)
 scores.append(v[:,:,-1])
 for j,name in enumerate(names):
  th=np.quantile(v[:4,:21,j],.9,method='higher')
  for i,s in enumerate(v[:,:,j]):
   neg=s[:27];pos=s[27:];out.writerow([i+1,mode,name,auc(neg,pos),sum(pos>th),sum(neg>th),th])
   if i>=4 and name in ['Spearman','LHRD-Dep']:print(i+1,mode,name,auc(neg,pos).round(3),sum(pos>th),sum(neg>th),th)
for i,a in enumerate(x):
 for k,r in enumerate(diag(a[3:])[:,0,1,0]):f.writerow([i+1,k+4,r,scores[0][i,k],scores[1][i,k]])
