import numpy as np,csv
from pathlib import Path
p=Path('multi')
x=np.array([1,4,2,7,3,8,6,5]);y=np.array([5,6,1,7,4,2,3,8]);n=len(x)
q=((x[:,None]>=x)&(y[:,None]>=y)).sum(1)
D=30*((n-2)*(n-3)*sum((q-1)*(q-2))+sum((x-1)*(x-2)*(y-1)*(y-2))-2*(n-2)*sum((x-2)*(y-2)*(q-1)))/np.prod(np.arange(n-4,n+1))
C=max(1-3*abs(np.diff(a[b.argsort()])).sum()/(n*n-1) for a,b in [(x,y),(y,x)])
h=np.bincount(4*(4*x//9)+4*y//9,minlength=16)
assert np.allclose(np.r_[D,C,np.corrcoef(x,y)[0,1],h],np.loadtxt(p/'check.txt',delimiter=','))
print('D xi S H check passed')
with open(p/'benchS.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow(['d','components','prep_ms','chunk_ms'])
 for d in [20,40,80]:
  for m in [4,5]:
   lines=[(p/f'noS{m}_{d}_{i}.txt').read_text().splitlines() for i in range(1,6)]
   v=np.array([r[-1].split(',')[1:] for r in lines],float)
   w.writerow([d,m,np.median(v[:,:2].sum(1)),np.median(v[:,2:4].sum(1))])
   for i,r in enumerate(lines,1):
    a=np.array([l.split(',')[1:] for l in r[:-1]],float)
    b=np.array([l.split(',')[1:] for l in (p/f'r{d}_{i}.csv').read_text().splitlines()[:20]],float)
    cols=[0,3,4]+([1] if m==5 else [])+[2]
    assert np.allclose(a[:,cols],b[:,cols])
