"""Run the recorded-before-analysis core/pair study, with resumable seed batches.
No parameter selection uses validation or alternative streams.
"""
from pathlib import Path
import os,sys,json,time,hashlib,argparse,copy
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
import pandas as pd
from core import *
W=Path(os.environ.get('LHRD_WORK_DIR','/tmp/lhrd-core-pairs-study'));W.mkdir(parents=True,exist_ok=True)
DATASETS=['wine','breast_cancer','elec','weather','covtype']
CFG=dict(version='core-pairs-2026-11-19-v1',methods=METHODS,source_datasets=DATASETS,
 stream_pilot_refs=12,stream_pilot_chunks=120,stream_calibration_seeds=40,stream_validation_seeds=100,
 stationary_chunks=120,stream_test_seeds=20,stream_test_chunks=60,
 stream_target_rate=.005,calibration_refinements=2,
 stream_pilot_seed=710000,stream_calibration_seed=720000,stream_validation_seed=820000,stream_test_seed=920000,
 synthetic_dimensions=[20,40,80],synthetic_ref_n=300,synthetic_chunk_n=100,
 synthetic_calibration_refs=40,synthetic_validation_refs=60,synthetic_null_chunks=40,synthetic_test_refs=160,
 synthetic_target_rate=.01,synthetic_calibration_seed=1120000,synthetic_validation_seed=1220000,synthetic_test_seed=1320000,
 bootstrap_replicates=5000,n_jobs=6,reference_renewal_chunks=3,reference_initial_n=500,permutations=500,
 primary_pair_ranking='maximum Hadamard-view location/dispersion score',stream_primary_tolerance=4,
 synthetic_cases=SYNCASES,
 hrdd_policy='native growing reference; alpha=.07,r=12,s=50,empirically calibrated theta',
 comparison_policy='all remaining methods share three-chunk reference renewal; rank methods use original reference-only p-values; other scores have held-out empirical cutoffs')
FINGERPRINT=hashlib.sha256(json.dumps(CFG,sort_keys=True).encode()+(ROOT/'core.py').read_bytes()+((ROOT/'scores.c') if (ROOT/'scores.c').exists() else (ROOT/'pyscores.py')).read_bytes()).hexdigest()[:20]

def dump(path,obj):
 path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,allow_nan=True));tmp.replace(path)

def checkpoint(spec,fn):
 key=hashlib.sha256(json.dumps([FINGERPRINT,spec],sort_keys=True).encode()).hexdigest()
 path=W/'checkpoints'/f'{key}.json'
 if path.exists():return json.loads(path.read_text())
 ans=fn();dump(path,ans);return ans


def all_scores(scorer,X):
 out={};info={}
 for g in ['rank','KS-max','Pearson-max','Spearman-max','global','Pair-Energy','HRDD']:
  vals,extra=scorer.compute(X,g);out.update({k:float(v) for k,v in vals.items()})
  if g=='rank':info['LHRD']=extra
  elif g in PAIR_METHODS:info[g]=extra
 return out,info


def synthetic_job(stage,d,seeds,thresholds=None):
 def work():
  rows=[];rng_offset={'calibration':CFG['synthetic_calibration_seed'],'validation':CFG['synthetic_validation_seed'],'test':CFG['synthetic_test_seed']}[stage]
  S=synthetic_cov(d);chol=np.linalg.cholesky(S)
  for rep in seeds:
   seed=rng_offset+rep;rng=np.random.default_rng(seed);R=rng.standard_normal((CFG['synthetic_ref_n'],d))@chol.T
   scorer=Scorer(R,seed+17000);cases=SYNCASES if stage=='test' else ['null']*CFG['synthetic_null_chunks']
   for i,case in enumerate(cases):
    if case=='null':X=rng.standard_normal((CFG['synthetic_chunk_n'],d))@chol.T;truth=[];marginal=[]
    else:X,truth,marginal=synthetic_current(rng,CFG['synthetic_chunk_n'],d,case,scorer.pairs)
    vals,infos=all_scores(scorer,X);truthset=set(truth);selected=set(map(tuple,scorer.pairs.tolist()))
    for m in METHODS:
     row=dict(stage=stage,d=d,rep=rep,seed=seed,chunk=i,case=case,method=m,score=vals[m],n_true_pairs=len(truth),truth_json=json.dumps(truth),marginal_json=json.dumps(marginal),coverage=(len(truthset&selected)/len(truthset) if truth else np.nan))
     if thresholds is not None:
      alarm=vals[m]>thresholds[str(d)][m];row['detected']=int(alarm)
     if stage=='test' and m in PAIR_METHODS:
      info=infos[m];order=np.argsort(-info['pair'],kind='stable');ranked=[tuple(scorer.pairs[j]) for j in order]
      row['top5_json']=json.dumps([[int(a),int(b)] for a,b in ranked[:5]])
      if truth:
       k=len(truth);hits=sum(p in truthset for p in ranked[:k]);top=int(ranked[0] in truthset)
       row.update(pair_top1=top,pair_precision_k=hits/k,pair_recall_k=hits/k,joint_top1=int(alarm)*top,joint_recall_k=int(alarm)*hits/k)
       row.update(conditional_top1=float(top) if alarm else np.nan,conditional_recall_k=float(hits/k) if alarm else np.nan)
      if m=='LHRD':
       row['pair_dominant']=int(info['flag']);row['alarm_and_pair_dominant']=int(alarm and info['flag'])
       row['raw_max']=info['raw_max']
       ex_order=np.argsort(-info['excess'],kind='stable');ex_pairs=[tuple(scorer.pairs[j]) for j in ex_order]
       row['excess_top1']=int(ex_pairs[0] in truthset) if truth and info['excess'].max()>0 else (0 if truth else np.nan)
     rows.append(row)
  return rows
 return checkpoint(['synthetic',stage,d,seeds,thresholds],work)


def poolstream(ds,scenario,seed):
 df,label=load_pool(ds);return make_stream(df,label,scenario,seed)


def pilot_job(ds,seeds):
 def work():
  rows=[]
  for rep in seeds:
   st=poolstream(ds,Scenario('none','none',n_chunks=CFG['stream_pilot_chunks']),CFG['stream_pilot_seed']+rep)
   scorer=Scorer(st.X_ref,st.seed+17000);hrdd=InstrumentedHRDD();hrdd.fit(st.X_ref,None,st.seed+17000)
   for t,(X,y) in enumerate(st.chunks):
    vals,_=all_scores(scorer,X);_,vals['HRDD']=hrdd.step(X,1.)
    for m,v in vals.items():rows.append(dict(dataset=ds,rep=rep,chunk=t,method=m,score=float(v)))
  return rows
 return checkpoint(['pilot',ds,seeds],work)


def stream_job(stage,ds,seeds,thresholds,scenario_index=None,round_id=None):
 def work():
  rows=[];scens=preset('full')
  for rep in seeds:
   if stage=='calibration':sc=Scenario('none','none',n_chunks=CFG['stationary_chunks']);seed=CFG['stream_calibration_seed']+rep
   elif stage=='validation':sc=Scenario('none','none',n_chunks=CFG['stationary_chunks']);seed=CFG['stream_validation_seed']+rep
   else:sc=scens[scenario_index];seed=CFG['stream_test_seed']+rep
   st=poolstream(ds,sc,seed);cache=Cache(st.X_ref,np.array([x for x,_ in st.chunks]),seed)
   for m in METHODS:
    for h in thresholds[ds][m]:
     result=replay(cache,m,h,localize=stage=='test')
     row=dict(stage=stage,dataset=ds,rep=rep,seed=seed,scenario=sc.name,drift_type=sc.drift_type,action=sc.action,kind=sc.kind,
              magnitude=sc.magnitude,k=sc.n_drifted_features,method=m,threshold=float(h),round=round_id,
              n_chunks=len(st.chunks),monitored=result['monitored'],warm=result['warm'],n_alarms=len(result['alarms']),alarms_json=json.dumps(result['alarms']))
     if stage=='test':
      row['events_json']=json.dumps([dict(t=e.t,features=e.features,label=e.label) for e in st.events])
      for tol in [4,8,12]:
       q=evaluate(st.events,result['alarms'],result['features'],len(st.chunks),tol)
       for key,val in q.items():row[key+('' if tol==4 else f'_tol{tol}')]=float(val)
     else:row['any_alarm']=int(bool(result['alarms']))
     rows.append(row)
  return rows
 return checkpoint(['stream',stage,ds,seeds,thresholds,scenario_index,round_id],work)


def collect(ex,jobs,label):
 futures=[ex.submit(fun,*args) for fun,args in jobs];out=[];n=len(futures)
 for j,f in enumerate(as_completed(futures),1):
  out.extend(f.result())
  if j%max(1,min(12,n//8))==0 or j==n:print(label,j,'/',n,flush=True)
 return pd.DataFrame(out)


def batches(n,k=5):return [list(range(i,min(i+k,n))) for i in range(0,n,k)]

def empirical_cut(x,target):
 u,c=np.unique(np.asarray(x),return_counts=True);rate=(len(x)-np.cumsum(c))/len(x)
 h=np.r_[(u[:-1]+u[1:])/2,np.nextafter(u[-1],np.inf)]
 loss=np.abs(np.log(np.maximum(rate,1e-15)/target));best=np.lexsort((-h,rate>target,loss))[0]
 return float(h[best])

def caltable(raw):
 q=raw.groupby(['dataset','method','threshold'],as_index=False).agg(alarms=('n_alarms','sum'),monitored=('monitored','sum'))
 q['rate']=q.alarms/q.monitored;q['loss']=np.abs(np.log(np.maximum(q.rate,1e-15)/CFG['stream_target_rate']))
 return q

def choose(table):
 out={ds:{} for ds in DATASETS}
 for (ds,m),a in table.groupby(['dataset','method']):
  a=a.assign(above=a.rate>CFG['stream_target_rate']).sort_values(['loss','above','threshold'],ascending=[True,True,False])
  out[ds][m]=[float(a.iloc[0].threshold)]
 return out

def refine(table):
 out={ds:{} for ds in DATASETS};target=CFG['stream_target_rate']
 for (ds,m),a in table.groupby(['dataset','method']):
  a=a.sort_values('threshold');lo=a[a.rate>target];hi=a[a.rate<=target]
  if len(lo) and len(hi):h=(float(lo.iloc[-1].threshold)+float(hi.iloc[0].threshold))/2
  elif len(lo):h=float(a.threshold.max())+.2*max(float(a.threshold.max()-a.threshold.min()),abs(float(a.threshold.max())),.001)
  else:h=float(a.threshold.min())-.2*max(float(a.threshold.max()-a.threshold.min()),abs(float(a.threshold.min())),.001)
  if m=='HRDD':h=float(h) # theta is compared by the original count rule
  out[ds][m]=[h]
 return out


def main():
 p=argparse.ArgumentParser();p.add_argument('--resume',action='store_true');p.add_argument('--synthetic-only',action='store_true');a=p.parse_args()
 old=W/'config.json'
 if old.exists():assert json.loads(old.read_text())==CFG,'Protocol changed; use a fresh scratch directory.'
 dump(old,CFG);dump(ROOT/'protocol.json',CFG)
 with ProcessPoolExecutor(max_workers=CFG['n_jobs']) as ex:
  synh={}
  if not (W/'synthetic_thresholds.json').exists():
   jobs=[(synthetic_job,('calibration',d,ss,None)) for d in CFG['synthetic_dimensions'] for ss in batches(CFG['synthetic_calibration_refs'])]
   cal=collect(ex,jobs,'synthetic calibration');cal.to_csv(W/'synthetic_calibration_raw.csv',index=False)
   for d in CFG['synthetic_dimensions']:
    synh[str(d)]={m:empirical_cut(cal[(cal.d==d)&(cal.method==m)].score,CFG['synthetic_target_rate']) for m in METHODS}
   dump(W/'synthetic_thresholds.json',synh)
  else:synh=json.loads((W/'synthetic_thresholds.json').read_text())
  for stage,n in [('validation',CFG['synthetic_validation_refs']),('test',CFG['synthetic_test_refs'])]:
   path=W/f'synthetic_{stage}_raw.csv'
   if path.exists():continue
   jobs=[(synthetic_job,(stage,d,ss,synh)) for d in CFG['synthetic_dimensions'] for ss in batches(n)]
   collect(ex,jobs,'synthetic '+stage).to_csv(path,index=False)
  if a.synthetic_only:return
  if not (W/'stream_pilot_raw.csv').exists():
   jobs=[(pilot_job,(ds,ss)) for ds in DATASETS for ss in batches(CFG['stream_pilot_refs'],3)]
   pilot=collect(ex,jobs,'stream pilot');pilot.to_csv(W/'stream_pilot_raw.csv',index=False)
  else:pilot=pd.read_csv(W/'stream_pilot_raw.csv')
  initial={ds:{} for ds in DATASETS}
  for (ds,m),b in pilot.groupby(['dataset','method']):
   qs=np.quantile(b.score,[.98,.99,.9925,.995,.9975,.999,.9995]);initial[ds][m]=[float(h) for h in np.unique(qs)]
  calpath=W/'stream_calibration_raw.csv';first=0;allcal=[]
  if calpath.exists():
   saved=pd.read_csv(calpath,float_precision='round_trip');allcal=[saved];first=int(saved['round'].max())+1;table=caltable(saved)
  grid=initial if not first else refine(table)
  for r in range(first,CFG['calibration_refinements']+1):
   jobs=[(stream_job,('calibration',ds,ss,grid,None,r)) for ds in DATASETS for ss in batches(CFG['stream_calibration_seeds'])]
   raw=collect(ex,jobs,f'stream calibration round{r}');allcal.append(raw);joined=pd.concat(allcal,ignore_index=True);joined.to_csv(calpath,index=False)
   table=caltable(joined);table.to_csv(W/'stream_calibration_curves.csv',index=False)
   dump(W/'stream_thresholds.json',choose(table));print(table.loc[table.groupby(['dataset','method']).loss.idxmin()].to_string(index=False),flush=True);grid=refine(table)
  thresholds=json.loads((W/'stream_thresholds.json').read_text())
  if not (W/'stream_validation_raw.csv').exists():
   jobs=[(stream_job,('validation',ds,ss,thresholds)) for ds in DATASETS for ss in batches(CFG['stream_validation_seeds'])]
   collect(ex,jobs,'stream validation').to_csv(W/'stream_validation_raw.csv',index=False)
  if not (W/'stream_test_raw.csv').exists():
   jobs=[(stream_job,('test',ds,ss,thresholds,i)) for ds in DATASETS for i in range(len(preset('full'))) for ss in batches(CFG['stream_test_seeds'])]
   collect(ex,jobs,'stream test').to_csv(W/'stream_test_raw.csv',index=False)
 print('ALL EXPERIMENTS COMPLETE',flush=True)

if __name__=='__main__':main()
