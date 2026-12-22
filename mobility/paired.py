import numpy as np,csv
rows=list(csv.reader(open('daily.csv')))
rng=np.random.default_rng(42)
with open('paired.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow(['series','method','AUC','AUC_dep_minus_method_L95','U95','TP_at_common_FP','FP','Saturday_TP'])
 for key in dict.fromkeys(r[0] for r in rows[1:]):
  a=np.array([r[3:] for r in rows if r[0]==key and r[2]=='test'],float).reshape(-1,4,10)
  m=len(a);b=rng.multinomial(m,[1/m]*m,5000)/m
  vals=[]
  for j in range(10):
   x=a[:,2:,j];y=a[:,:2,j]
   d=x[:,:,None,None]-y[None,None,:,:]
   mat=((d>0)+.5*(d==0)).mean((1,3))
   vals.append((mat.mean(),np.einsum('bi,ij,bj->b',b,mat,b)))
  budget=m//5
  js=[1,2,3,4,5,6,7,8,9]
  while any(sum(np.sort(a[:,:2,j].ravel())>np.sort(a[:,:2,j].ravel())[-budget-1])!=budget for j in js):budget-=1
  for j in js:
   x=a[:,2:,j];y=a[:,:2,j]
   t=np.sort(y.ravel())[-budget-1]
   w.writerow([key,rows[0][j+3],round(vals[j][0],4),*np.round(np.quantile(vals[-1][1]-vals[j][1],[.025,.975]),4),(x>t).sum(),budget,(x[:,0]>t).sum()])
