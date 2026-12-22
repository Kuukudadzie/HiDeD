from screen import *
from det import compute,names
import det
cases=[('U1',13,14,43,15),('U2',10,11,35,1),('X1',12,18,38,41),('X2',10,9,34,35)]
def calc(case):
 key,a,b,i,j=case
 z=source();data=[];rows=[]
 for person in range(1,9):
  x=np.stack([get(z,t,person)[:,:,[i-1,j-1]] for t in (a,b)])
  data.append(x)
  for mode in ['raw','rank']:
   y=x if mode=='raw' else ranks(x.reshape(-1,125,2)).reshape(x.shape)/126
   det.rng=np.random.default_rng(87300+person)
   sc=np.array(list(compute(y[0,:3].reshape(-1,2),np.vstack([y[0,3:],y[1,3:]]))))
   assert np.isfinite(sc).all()
   for l,row in enumerate(sc):rows.append([key,person,mode,l//57,l%57+4,*row])
  print(key,person,flush=True)
 np.save(p/(key+'.npy'),data)
 with open(p/(key+'.csv'),'w',newline='') as f:
  w=csv.writer(f);w.writerow(['case','person','mode','changed','segment',*names[:-1]]);w.writerows(rows)
if __name__=='__main__':
 import concurrent.futures
 with concurrent.futures.ProcessPoolExecutor(4) as ex:list(ex.map(calc,cases))
