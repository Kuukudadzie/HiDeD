import numpy as np,zipfile,sys,csv
from pathlib import Path
p=Path(__file__).parent
def get(z,a,i):
 return np.stack([np.fromstring(z.read(f'data/a{a:02d}/p{i}/s{k:02d}.txt').strip().replace(b'\n',b','),sep=',').reshape(125,45) for k in range(1,61)])
def center(x):
 x=x-x.mean(1,keepdims=True)
 return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-10)
def ranks(x):
 n=x.shape[1];m=x.transpose(0,2,1).reshape(-1,n)
 out=np.empty_like(m)
 for k in range(0,len(m),250):
  b=m[k:k+250];idx=np.argsort(b,axis=1);v=np.take_along_axis(b,idx,1)
  group=np.column_stack((np.ones(len(b),bool),v[:,1:]!=v[:,:-1])).ravel()
  h=np.flatnonzero(group);l=np.diff(np.r_[h,v.size]);t=np.repeat((h%n)+(l+1)/2,l).reshape(b.shape)
  np.put_along_axis(out[k:k+250],idx,t,1)
 return out.reshape(x.shape[0],x.shape[2],n).transpose(0,2,1)
def diag(x):
 z=center(ranks(x));g=center(abs(z))
 prod=lambda a,b:a.transpose(0,2,1)@b
 return np.stack([prod(z,z),prod(g,z),prod(g,g)],axis=-1)
def source():
 return zipfile.ZipFile(sys.argv[1] if len(sys.argv)>1 else next((Path.home()/'Downloads').glob('daily+and+sports+activities*.zip')))
if __name__=='__main__':
 z=source()
 a=np.stack([[diag(get(z,i,j)) for j in range(1,5)] for i in range(1,20)])
 np.save(p/'screen.npy',a.astype('f'))
 for mode in [1,2,3]:
  r,u,x=a.transpose(5,0,1,2,3,4)
  def score(v):
   return np.mean(v,2)-(1.6 if mode==3 else .7)*np.mean(abs(r),2)-((.45 if mode==3 else .4)*(abs(u)+abs(u.swapaxes(-1,-2))).mean(2) if mode>=2 else 0)
  v=score(u if mode==1 else x)
  if mode==1:v=np.maximum(v,-u.mean(2)-.7*abs(r).mean(2))
  s=v.mean(1)-v.std(1)*.5
  for i in range(45):s[:,i,i]=-2
  for j in np.argsort(s.max((1,2)))[::-1][:7]:
   h,k=np.unravel_index(s[j].argmax(),(45,45))
   print(mode,j+1,h+1,k+1,round(s[j,h,k],2),a[j,:,:,h,k].mean(1).round(2).T.tolist())
