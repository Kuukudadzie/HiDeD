from measure import *
import matplotlib.pyplot as plt
def auc(neg,pos):
 z=pos[:,None]-neg
 return np.mean((z>0)+.5*(z==0))
def file(name,header):
 f=open(p/(name+'.csv'),'w',newline='');w=csv.writer(f);w.writerow(header.split());return w
g=file('results','case mode method meanAUC AUC5 AUC6 AUC7 AUC8 threshold TP FP positives controls')
h=file('shape','case person activity meanSpearman meanAbsSpearman U X positiveStrong negativeStrong meanPearson KSmaxMedian')
e=file('scores','case person mode changed segment Dep')
qlog=file('scales','case mode L S D xi H')
fig,axes=plt.subplots(2,4,figsize=(11,6),layout='constrained')
for j,(key,a,b,ii,jj) in enumerate(cases):
 data=np.load(p/(key+'.npy'))
 for k,xx in enumerate(data[4:],5):
  for m,t in enumerate([a,b]):
   x=xx[m,3:];r,u,v=diag(x)[:,0,1,:].T
   pr=(center(x)[:,:,0]*center(x)[:,:,1]).sum(1)
   rr=xx[0,:3].reshape(-1,2)
   ks=[]
   for window in x:
    def diff(y,z):
     s=np.r_[y,z];return np.max(abs(np.searchsorted(np.sort(y),s,'right')/len(y)-np.searchsorted(np.sort(z),s,'right')/len(z)))
    ks.append(max(diff(y,z) for y,z in zip(window.T,rr.T)))
   h.writerow([key,k,t,r.mean(),abs(r).mean(),u.mean(),v.mean(),sum(r>.8),sum(r<-.8),pr.mean(),np.median(ks)])
   if k==5:
    ax=axes[m,j];z=ranks(x)/126
    ax.scatter(*z.reshape(-1,2).T,s=.65,c='#186680' if not m else '#a44416',alpha=.14,rasterized=True,edgecolors='none')
    ax.set(title=f'{key}   ·   A{t}   /   {ii}, {jj}',xlim=(0,1),ylim=(0,1),aspect='equal',xticks=[0,.5,1],yticks=[0,.5,1])
    if not j:ax.set_ylabel('Reference activity' if not m else 'Other activity')
 for mode in ['raw','rank']:
  rows=list(csv.reader(open(p/(key+'.csv'))))[1:];z=np.array([r[5:] for r in rows if r[2]==mode],float).reshape(8,2,57,9)
  cal=z[:4,0].reshape(-1,9)
  q=np.array([np.quantile(cal[:,l],1-.1*w,method='higher') for l,w in enumerate([.4]+[.15]*4)])
  assert min(q)>0
  qlog.writerow([key,mode,*q])
  s=np.concatenate([z,(z[:,:,:,:5]/q).max(3,keepdims=True)],axis=3)
  for person,ss in enumerate(s,1):
   for state,zz in enumerate(ss):
    for seg,score in enumerate(zz,4):e.writerow([key,person,mode,state,seg,score[-1]])
  for l,name in enumerate(names):
   w=s[:,:,:,l];A=[auc(*t) for t in w[4:]]
   th=np.quantile(w[:4,0],.9,method='higher');fp,tp=(w[4:]>th).sum((0,2))
   g.writerow([key,mode,name,np.mean(A),*A,th,tp,fp,228,228])
   if name in ['Energy','KS','LHRD-Dep','H','xi','MMD','Spearman']:print(key,mode,name,round(np.mean(A),3),tp,fp)
fig.supxlabel('Within-window ranks divided by 126   ·   Participant 5   ·   57 windows per panel',fontsize=11)
fig.savefig(p/'profiles.pdf',dpi=180);fig.savefig(p/'profiles.png',dpi=105)
