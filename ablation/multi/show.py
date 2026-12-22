import numpy as np,csv,matplotlib.pyplot as plt
from pathlib import Path
p=Path('multi')
def read(name):return list(csv.DictReader(open(p/(name+'.csv'))))
data=read('cases')
r=read('ranking')
k=['H','xi','xi+H','L+xi+H','L+S+xi+H','L+D+xi+H','L+S+D+xi+H']
for t in ['val','test']:
 for a in r:
  if a['split']==t and a['mode']=='fixed' and a['alpha']=='0.01' and (a['config'] in k or a['eligible']=='True'):print(t,a['config'],*[round(float(a[x]),4) for x in ['macroF1','worst_regret','hiddenF1','FA','FAmax','lower_vs_best']],a['eligible'])
b=np.load(p/'test_boot.npy')
for i in [24,26,28]:print(i+1,'vs full',np.quantile(b[:,i]-b[:,-1],[.025,.05,.975]))
data=[v for v in data if v['split']=='test' and v['mode']=='fixed' and v['alpha']=='0.01']
f=list(dict.fromkeys(v['family'] for v in data))
def mean(c,g):return np.mean([float(v['F1']) for v in data if v['config']==c and v['family']==g])
A=np.array([[mean(c,g) for c in k] for g in f])
fig,ax=plt.subplots(figsize=(9,7),layout='constrained')
ax.imshow(A,cmap='Blues',vmin=0,vmax=1,aspect='auto')
ax.xaxis.tick_top();ax.set_xticks(range(len(k)),[s.replace('xi','ξ').replace('+','') for s in k]);ax.set_yticks(range(len(f)),f)
for (i,j),v in np.ndenumerate(A):ax.text(j,i,f'{v:.3f}',ha='center',va='center',color='white' if v>.58 else '#1a3551',weight='bold' if v==max(A[i]) else 'normal')
ax.set_title('Simulation of component subsets   |   mean window score in 14 change families',pad=18)
ax.set_xlabel('Thresholds from calibration at a false-alarm target of 1%   •   d = 20, 40, 80   •   200 test references per case   •   bold: best in row')
fig.savefig(p/'comparison.png',dpi=180)
with open(p/'position.csv','w',newline='') as h:
 w=csv.writer(h);w.writerow(['case','d',*k])
 for s in dict.fromkeys(v['case'] for v in data):
  for d in ['20','40','80','all']:
   vals=[np.mean([float(v['recall']) for v in data if v['case']==s and (v['d']==d or d=='all') and v['config']==c]) for c in k]
   w.writerow([s,d,*vals])
   if d=='all' and s in ['X95_m','X95_u','linear_m','linear_u','P295_u','flipU_u','replaceP2_u','lossP2_m','scale','shift','mixture_u']:print(s,np.round(vals,3))
