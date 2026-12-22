"""Core-statistic comparison. Original source is copied byte-for-byte into source/.
No fitting, feature/pair selection or bandwidth selection uses the test chunk.
"""
from pathlib import Path
import sys,ctypes,hashlib,subprocess,os,copy
from functools import lru_cache
import numpy as np
from scipy import stats
from scipy.spatial.distance import pdist
from scipy.sparse import csr_matrix
ROOT=Path(__file__).resolve().parent
SOURCE=ROOT/'source'
if not SOURCE.exists():SOURCE=ROOT.parent/'lhrd-memory-study/source'
sys.path.insert(0,str(SOURCE))
from driftbench.detectors.lhrd import LHRD
from driftbench.detectors.academic import HRDD as OriginalHRDD
from driftbench.datasets import load_pool
from driftbench.inject import Scenario,make_stream,preset,DriftEvent
from driftbench.metrics import evaluate
load_pool=lru_cache(maxsize=None)(load_pool)
METHODS=['LHRD','LHRD-no-pairs','LHRD-no-disp','KS-max','Pearson-max','Spearman-max','Energy','MMD','Pair-Energy','HRDD']
PAIR_METHODS=['LHRD','Pearson-max','Spearman-max','Pair-Energy']
if (ROOT/'scores.c').exists():
 sha=hashlib.sha256((ROOT/'scores.c').read_bytes()).hexdigest()[:16]
 libpath=Path('/tmp')/('lhrd_pairs_'+sha+'.so')
 if not libpath.exists():
  tmp=Path(str(libpath)+f'.{os.getpid()}.tmp.so')
  subprocess.run(['cc','-O3','-ffp-contract=off','-fno-fast-math','-shared','-fPIC',str(ROOT/'scores.c'),'-o',str(tmp),'-lm'],check=True,capture_output=True)
  tmp.replace(libpath)
 LIB=ctypes.CDLL(str(libpath));D=np.ctypeslib.ndpointer(dtype=np.float64,flags='ALIGNED');I=np.ctypeslib.ndpointer(dtype=np.int64,flags='ALIGNED');L=ctypes.c_long
 LIB.ranks.argtypes=[D,D,D,D,L,L,L,D,D];LIB.ranks.restype=None
 LIB.ksmax.argtypes=[D,D,L,L,L,D];LIB.ksmax.restype=None
 LIB.pairterms.argtypes=[D,D,I,L,L,L,L,ctypes.c_int,D];LIB.pairterms.restype=None
 LIB.globalterms.argtypes=[D,D,L,L,L,ctypes.c_int,ctypes.c_double,D];LIB.globalterms.restype=None
 BACKEND='C'
else:  # no scores.c in the bundle and usually no C compiler on Windows: same four routines in NumPy
 sys.path.insert(0,str(ROOT))
 import pyscores as LIB
 BACKEND='python'

def corr(x):
 with np.errstate(invalid='ignore',divide='ignore'):return np.nan_to_num(np.corrcoef(x,rowvar=False))

def pairterms(a,b,p,same=False):
 out=np.empty(len(p));LIB.pairterms(a,b,p,len(a),len(b),a.shape[1],len(p),int(same),out);return out

def globalterms(a,b,gamma,same=False):
 out=np.empty(2);LIB.globalterms(a,b,len(a),len(b),a.shape[1],int(same),float(gamma),out);return out

class Scorer:
 def __init__(self,R,seed=0,B=500):
  self.seed=seed;self.det=LHRD(use_cusum=False,n_perm=B);self.det.fit(R,None,seed)
  self.R=np.ascontiguousarray((R-self.det.med)/self.det.iqr);self.N,self.d=self.R.shape
  self.pairs=np.ascontiguousarray(self.det.pairs,dtype=np.int64)
  self.sv=np.asfortranarray(self.det.sV);self.sd=np.asfortranarray(self.det.sD);self.vm=np.ascontiguousarray(self.det.vmed)
  self.sortedR=np.asfortranarray(np.sort(self.R,axis=0));self.nulls=None;self.rr_pair=None;self.rr_global=None
  self.pref=corr(self.R);self.sref=None
 def rank(self,X):
  V=np.ascontiguousarray(self.det._views(X));v=V.shape[1];loc=np.empty(v);disp=np.empty(v)
  LIB.ranks(self.sv,self.sd,self.vm,V,self.N,len(X),v,loc,disp)
  return loc,disp
 def null(self,n):
  if self.nulls is None:
   det=self.det;N=self.N;m=min(n,N//2);B=det.B
   rV=stats.rankdata(det.Vref,axis=0);rD=stats.rankdata(det.Dref,axis=0)
   idx=np.empty((B,m),int)
   for b in range(B):idx[b]=det.rng.permutation(N)[:m]
   A=csr_matrix((np.ones(B*m),(np.repeat(np.arange(B),m),idx.ravel())),shape=(B,N));den=m*(N-m);c0=m*(m+1)/2
   loc=np.abs(2*(A@rV-c0)/den-1);disp=np.abs(2*(A@rD-c0)/den-1);s=np.maximum(loc,disp)
   self.nulls={'LHRD':np.sort(s.max(1)),'LHRD-no-pairs':np.sort(s[:,:self.d].max(1)),'LHRD-no-disp':np.sort(loc.max(1))}
  return self.nulls
 def pairenergy(self,Z):
  if self.rr_pair is None:
   self.energy_pairs=np.ascontiguousarray(np.vstack([np.column_stack([np.arange(self.d),np.arange(self.d)]),self.pairs]),dtype=np.int64)
   self.rr_pair=pairterms(self.R,self.R,self.energy_pairs,True)
  return (2*pairterms(self.R,Z,self.energy_pairs)-self.rr_pair-pairterms(Z,Z,self.energy_pairs,True))/np.sqrt(2)
 def global_score(self,Z):
  if self.rr_global is None:
   sq=pdist(self.R,'sqeuclidean');self.gamma=1/(np.median(sq)+1e-12)
   self.rr_global=globalterms(self.R,self.R,self.gamma,True)
  cross=globalterms(self.R,Z,self.gamma);xx=globalterms(Z,Z,self.gamma,True)
  n=len(Z)
  mmd=(self.N*self.rr_global[1]-1)/(self.N-1)+(n*xx[1]-1)/(n-1)-2*cross[1]
  return 2*cross[0]-self.rr_global[0]-xx[0],mmd
 def compute(self,X,group):
  Z=np.ascontiguousarray((X-self.det.med)/self.det.iqr)
  if group=='HRDD':
   if not hasattr(self,'hrdd'):
    self.hrdd=InstrumentedHRDD(theta=1.);self.hrdd.fit(self.det.ref,None,self.seed+39001)
   return {'HRDD':self.hrdd.raw(X)},{}
  if group=='rank':
   loc,disp=self.rank(X);s=np.maximum(loc,disp);d=self.d;P=len(self.pairs)
   raw={'LHRD':s.max(),'LHRD-no-pairs':s[:d].max(),'LHRD-no-disp':loc.max()};res={}
   for m,t in raw.items():
    a=self.null(len(X))[m];p=(1+len(a)-np.searchsorted(a,t,'left'))/(len(a)+1);res[m]=-np.log(p)
   pair=np.maximum(s[d:d+P],s[d+P:]);ex=np.maximum(0.,pair-np.maximum(s[self.pairs[:,0]],s[self.pairs[:,1]]))
   feat=s[:d].copy()
   for (i,j),e in zip(self.pairs,ex):
    w=(s[i]+.001)/(s[i]+s[j]+.002);feat[i]+=w*e;feat[j]+=(1-w)*e
   return res,dict(pair=pair,excess=ex,features=feat,flag=bool(pair.max()>s[:d].max()),raw_max=float(s.max()))
  if group=='KS-max':
   a=np.empty(1);LIB.ksmax(self.sortedR,Z,self.N,len(Z),self.d,a)
   return {'KS-max':float(a[0])},{}
  if group in ['Pearson-max','Spearman-max']:
   if group=='Pearson-max':cr=corr(Z);ref=self.pref
   else:
    if self.sref is None:self.sref=corr(stats.rankdata(self.R,axis=0))
    cr=corr(stats.rankdata(Z,axis=0));ref=self.sref
   p=self.pairs;s=np.abs(cr[p[:,0],p[:,1]]-ref[p[:,0],p[:,1]])
   return {group:float(s.max())},dict(pair=s)
  if group=='global':
   e,m=self.global_score(Z);return {'Energy':float(e),'MMD':float(m)},{}
  if group=='Pair-Energy':
   scores=self.pairenergy(Z)
   return {'Pair-Energy':float(scores.max())},dict(pair=scores[self.d:])
  raise ValueError(group)

def group(method):
 if method.startswith('LHRD'):return 'rank'
 if method in ['Energy','MMD']:return 'global'
 return method

class Cache:
 def __init__(self,R,chunks,seed):self.R=R;self.chunks=chunks;self.seed=seed;self.refs={};self.values={}
 def ref(self,key):
  if key not in self.refs:
   t,g=key;R=self.R if g==0 else self.chunks[t+1:t+4].reshape(-1,self.R.shape[1])
   self.refs[key]=Scorer(R,self.seed+17000+g*1009)
  return self.refs[key]
 def score(self,key,t,m):
  k=(key,t,group(m))
  if k not in self.values:self.values[k]=self.ref(key).compute(self.chunks[t],group(m))
  return self.values[k]

class InstrumentedHRDD(OriginalHRDD):
 def raw(self,X):
  c=self._forward(X);s_eff=min(self.s,len(c),len(self.C))
  cc=c[self.rng.integers(0,len(c),size=(self.r,s_eff)),:]
  pc=self.C[self.rng.integers(0,len(self.C),size=(self.r,s_eff)),:]
  vp=(np.var(cc,axis=1,ddof=1)+np.var(pc,axis=1,ddof=1))/2
  t=np.abs(pc.mean(1)-cc.mean(1))/np.sqrt(vp*(2/s_eff)+1e-12)
  self.pending=c
  self.last_count=int(np.sum(t>self.t_crit))
  return float(self.last_count/(self.input_dim*self.r))
 def step(self,X,h):
  score=self.raw(X);alarm=bool(self.last_count>h*self.input_dim*self.r)
  self.C=self.pending if alarm else np.vstack((self.C,self.pending))
  return alarm,score

def replay(cache,method,h,localize=False):
 if method=='HRDD':
  model=InstrumentedHRDD(theta=h);model.fit(cache.R,None,cache.seed+17000)
  alarms=[]
  for t,X in enumerate(cache.chunks):
   alarm,_=model.step(X,h)
   if alarm:alarms.append(t)
  return dict(alarms=alarms,features={},monitored=len(cache.chunks),warm=0)
 t=0;key=(-1,0);a=[];features={};monitored=0
 while t<len(cache.chunks):
  scores,info=cache.score(key,t,method);monitored+=1
  if scores[method]>h:
   a.append(t)
   if localize and method=='LHRD':features[t]=info['features']
   key=(t,key[1]+1);t+=4
  else:t+=1
 return dict(alarms=a,features=features,monitored=monitored,warm=len(cache.chunks)-monitored)


def synthetic_cov(d):
 S=np.eye(d);S[0,1]=S[1,0]=.6;S[0,2]=S[2,0]=.6;S[1,2]=S[2,1]=.36
 for i,j in [(3,4),(5,6),(7,8)]:S[i,j]=S[j,i]=.6
 return S

SYNCASES=['drop-one','reverse-one','drop-two-disjoint','drop-two-overlap','new-monitored','new-unmonitored','nonlinear-monitored','nonlinear-unmonitored','marginal-one','marginal-shared','scale-one','mixed']

def synthetic_current(rng,N,d,case,pairs):
 S=synthetic_cov(d);truth=[];changed=[];X=None;selected=set(map(tuple,pairs.tolist()))
 if case in ['drop-one','mixed']:truth=[(0,1)];S[0,1]=S[1,0]=0.
 elif case=='reverse-one':truth=[(0,1)];S[0,1]=S[1,0]=-.3
 elif case=='drop-two-disjoint':truth=[(0,1),(3,4)];S[0,1]=S[1,0]=S[3,4]=S[4,3]=0.
 elif case=='drop-two-overlap':truth=[(0,1),(0,2)];S[0,1]=S[1,0]=S[0,2]=S[2,0]=0.
 elif case.startswith('new-') or case.startswith('nonlinear-'):
  want=case.endswith('-monitored') and not case.endswith('-unmonitored')
  cand=[(i,j) for i in range(9,d) for j in range(i+1,d) if (((i,j) in selected)==want)]
  if not cand:raise ValueError('No eligible noise pair')
  target=cand[0];truth=[target]
  if case.startswith('new-'):i,j=target;S[i,j]=S[j,i]=.6
 X=rng.standard_normal((N,d))@np.linalg.cholesky(S).T
 if case.startswith('nonlinear-'):
  i,j=truth[0];X[:,j]=rng.choice([-1.,1.],N)*(.95*X[:,i]+np.sqrt(1-.95**2)*rng.standard_normal(N))
 if case=='marginal-one':X[:,0]+=.75;changed=[0]
 if case=='marginal-shared':X[:,[0,1]]+=.75;changed=[0,1]
 if case=='scale-one':X[:,0]*=1.7;changed=[0]
 if case=='mixed':X[:,9]+=.75;changed=[9]
 return X,truth,changed
