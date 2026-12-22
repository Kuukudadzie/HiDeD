"""Prespecified seed/reference-cluster analysis; no detector tuning here."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from core import ROOT,METHODS,PAIR_METHODS,SYNCASES
from run_study import W,CFG,empirical_cut
T=W/'tables';T.mkdir(exist_ok=True)


def summarize(df,groups,metrics,B=5000,seed=771):
 reps=sorted(df.rep.unique());N=len(reps);weights=np.random.default_rng(seed).multinomial(N,np.full(N,1/N),size=B)
 rows=[]
 for metric in metrics:
  if metric not in df:continue
  z=df.groupby(['rep']+groups,dropna=False)[metric].agg(['sum','count'])
  A=z['sum'].unstack(groups).reindex(reps).fillna(0)
  C=z['count'].unstack(groups).reindex(index=reps,columns=A.columns).fillna(0)
  den=C.to_numpy(float).sum(0);num=A.to_numpy(float).sum(0)
  with np.errstate(invalid='ignore',divide='ignore'):boot=(weights@A.to_numpy(float))/(weights@C.to_numpy(float))
  for j,col in enumerate(A.columns):
   if not den[j]:continue
   vals=boot[:,j];vals=vals[np.isfinite(vals)]
   key=col if isinstance(col,tuple) else (col,)
   rows.append(dict(zip(groups,key),metric=metric,mean=num[j]/den[j],ci95_low=np.quantile(vals,.025),ci95_high=np.quantile(vals,.975),n_units=int(den[j]),n_seed_clusters=int((C.iloc[:,j]>0).sum())))
 return pd.DataFrame(rows)


def holm(p):
 p=np.asarray(p);order=np.argsort(p);out=np.empty(len(p));out[order]=np.minimum(1,np.maximum.accumulate(p[order]*(len(p)-np.arange(len(p)))))
 return out


def paired(df,metric,base='LHRD',refs=None,family='secondary',seed=881):
 if refs is None:refs=[m for m in METHODS if m!=base]
 P=df.groupby(['rep','method'])[metric].mean().unstack('method');P=P.dropna(subset=[base]);N=len(P)
 rng=np.random.default_rng(seed);weights=rng.multinomial(N,np.full(N,1/N),size=5000)/N
 signs=rng.choice([-1.,1.],size=(49999,N));rows=[]
 for m in refs:
  if m not in P:continue
  a=P[base].to_numpy()-P[m].to_numpy();valid=np.isfinite(a)
  if not valid.all():continue
  boot=weights@a;point=a.mean();p=(1+np.sum(np.abs(signs@a/N)>=abs(point)-1e-14))/50000
  rows.append(dict(metric=metric,method=base,reference=m,difference=point,ci95_low=np.quantile(boot,.025),ci95_high=np.quantile(boot,.975),p_signflip=p,n_seed_clusters=N,family=family))
 out=pd.DataFrame(rows)
 if len(out):out['p_holm']=holm(out.p_signflip)
 return out


def synthetic():
 v=pd.read_csv(W/'synthetic_validation_raw.csv');s=pd.read_csv(W/'synthetic_test_raw.csv')
 summarize(v,['d','method'],['detected']).to_csv(T/'synthetic_null_validation.csv',index=False)
 metrics=['detected','pair_top1','pair_precision_k','pair_recall_k','joint_top1','joint_recall_k','conditional_top1','conditional_recall_k','coverage','pair_dominant','alarm_and_pair_dominant','excess_top1']
 summarize(s,['d','case','method'],metrics).to_csv(T/'synthetic_case_results.csv',index=False)
 a=s[s.n_true_pairs>0]
 summarize(a,['method'],metrics).to_csv(T/'pair_localization_overall.csv',index=False)
 summarize(a,['d','method'],metrics).to_csv(T/'pair_localization_dimension.csv',index=False)
 p=paired(a,'joint_top1',refs=[m for m in PAIR_METHODS if m!='LHRD'],family='primary_joint_pair_top1')
 p.to_csv(T/'pair_paired_comparisons.csv',index=False)
 # Calibration-aware bootstrap recomputes cutoffs from resampled calibration references.
 # It does not alter any of the deployed/frozen point estimates.
 c=pd.read_csv(W/'synthetic_calibration_raw.csv');reps=sorted(c.rep.unique());rt=sorted(s.rep.unique());rv=sorted(v.rep.unique());dims=CFG['synthetic_dimensions'];ms=PAIR_METHODS
 ca={};ta={};va={};rank={};depindices=[SYNCASES.index(k) for k in SYNCASES if k not in ['marginal-one','marginal-shared','scale-one']]
 for d in dims:
  ca[d]={};ta[d]={};va[d]={};rank[d]={}
  for m in ms:
   ca[d][m]=c[(c.d==d)&(c.method==m)].pivot(index='rep',columns='chunk',values='score').reindex(reps).to_numpy()
   ta[d][m]=s[(s.d==d)&(s.method==m)].pivot(index='rep',columns='case',values='score').reindex(index=rt,columns=SYNCASES).to_numpy()
   rank[d][m]=s[(s.d==d)&(s.method==m)].pivot(index='rep',columns='case',values='pair_top1').reindex(index=rt,columns=SYNCASES).fillna(0).to_numpy()
   va[d][m]=v[(v.d==d)&(v.method==m)].pivot(index='rep',columns='chunk',values='score').reindex(rv).to_numpy()
 rng=np.random.default_rng(440077);brows=[]
 for b in range(1000):
  ci=rng.integers(len(reps),size=len(reps));ti=rng.integers(len(rt),size=len(rt));vi=rng.integers(len(rv),size=len(rv));agg={m:[] for m in ms}
  for d in dims:
   for m in ms:
    h=empirical_cut(ca[d][m][ci].ravel(),CFG['synthetic_target_rate']);det=ta[d][m][ti]>h
    jt=(det[:,depindices]*rank[d][m][ti][:,depindices]).mean();fa=(va[d][m][vi]>h).mean();agg[m].append(jt)
    brows.append(dict(bootstrap=b,d=d,method=m,null_rate=fa,joint_top1=jt))
  for m in ms:brows.append(dict(bootstrap=b,d=0,method=m,null_rate=np.nan,joint_top1=np.mean(agg[m])))
 boot=pd.DataFrame(brows);boot.to_csv(W/'synthetic_calibration_aware_bootstrap.csv',index=False)
 B=boot[boot.d==0].pivot(index='bootstrap',columns='method',values='joint_top1');rows=[]
 for m in ms:
  if m=='LHRD':continue
  diff=B['LHRD']-B[m];point=p.loc[p.reference==m,'difference'].iloc[0]
  rows.append(dict(metric='joint_top1',method='LHRD',reference=m,difference=point,ci95_low=diff.quantile(.025),ci95_high=diff.quantile(.975),bootstrap_replicates=1000,calibration_uncertainty_included=True))
 pd.DataFrame(rows).to_csv(T/'pair_calibration_aware_comparisons.csv',index=False)
 print('Synthetic summaries complete',flush=True)


def confirmation():
 s=pd.read_csv(W/'confirmation_raw.csv');a=s[s.n_true_pairs>0]
 metrics=['detected','pair_top1','pair_precision_k','pair_recall_k','joint_top1','joint_recall_k','conditional_top1']
 summarize(s,['d','case','method'],metrics).to_csv(T/'confirmation_case_results.csv',index=False)
 summarize(a,['method'],metrics).to_csv(T/'confirmation_overall.csv',index=False)
 results=[]
 for case,mask in [('mixed',a.case=='mixed'),('pure-monitored-dependence',~a.case.isin(['mixed','new-unmonitored','nonlinear-unmonitored'])),('all-dependence-and-mixed',np.ones(len(a),bool))]:
  p=paired(a[mask],'joint_top1',base='LHRD-excess',refs=['LHRD-raw','Pearson-max','Spearman-max'],family='confirmation_'+case)
  p['scope']=case;results.append(p)
 pd.concat(results,ignore_index=True).to_csv(T/'confirmation_paired.csv',index=False)
 print('Confirmation summaries complete',flush=True)


def streams():
 v=pd.read_csv(W/'stream_validation_raw.csv');s=pd.read_csv(W/'stream_test_raw.csv')
 v['alarm_rate100']=100*v.n_alarms/v.monitored
 # Rate is a ratio of total counts, so bootstrap both numerator and exposure.
 null=[];rng=np.random.default_rng(3939);reps=sorted(v.rep.unique());N=len(reps);weights=rng.multinomial(N,np.full(N,1/N),size=5000)
 for (ds,m),g in v.groupby(['dataset','method']):
  g=g.set_index('rep').reindex(reps);a=g.n_alarms.to_numpy();e=g.monitored.to_numpy();boot=100*(weights@a)/(weights@e)
  null.append(dict(dataset=ds,method=m,alarms=int(a.sum()),monitored=int(e.sum()),alarms_per100=100*a.sum()/e.sum(),ci95_low=np.quantile(boot,.025),ci95_high=np.quantile(boot,.975),probability_any=float(g.any_alarm.mean()),n_seed_clusters=N))
 pd.DataFrame(null).to_csv(T/'stream_null_validation.csv',index=False)
 a=s[(s.kind=='virtual')&(s.drift_type!='none')].copy();a['n_events']=a.events_json.apply(lambda x:len(json.loads(x)))
 a['penalized_delay4']=(a.delay.fillna(0)*a.tp+4*a.missed)/a.n_events
 metrics=['f1','precision','recall','false_alarms','delay','penalized_delay4','f1_tol8','f1_tol12','D1','D2','R','loc_top1','loc_preck']
 summarize(a,['method'],metrics).to_csv(T/'stream_overall.csv',index=False)
 summarize(a,['action','method'],metrics).to_csv(T/'stream_by_action.csv',index=False)
 summarize(a,['drift_type','method'],metrics).to_csv(T/'stream_by_temporal.csv',index=False)
 summarize(a,['dataset','method'],metrics).to_csv(T/'stream_by_source.csv',index=False)
 metrics_short=['f1','recall','precision','false_alarms','penalized_delay4']
 results=[]
 for metric in metrics_short:
  results.append(paired(a,metric,family='primary_stream_F1' if metric=='f1' else 'secondary_'+metric))
 # Equal action weights are secondary; primary weights each scenario equally.
 balanced=a.groupby(['rep','method','action']).f1.mean().groupby(['rep','method']).mean().reset_index()
 p=paired(balanced,'f1',family='secondary_action_balanced');p['metric']='action_balanced_f1';results.append(p)
 pd.concat(results,ignore_index=True).to_csv(T/'stream_paired_comparisons.csv',index=False)
 neg=s[s.kind=='real'];summarize(neg,['method'],['n_alarms','f1','recall','false_alarms']).to_csv(T/'label_only_controls.csv',index=False)
 print('Stream summaries complete',flush=True)


def main():
 if not (T/'pair_calibration_aware_comparisons.csv').exists():synthetic()
 if (W/'confirmation_raw.csv').exists():confirmation()
 if (W/'stream_test_raw.csv').exists():streams()
 if (W/'native_results.csv').exists():
  pd.read_csv(W/'native_results.csv').to_csv(T/'native_stream_results.csv',index=False)
  pd.read_csv(W/'native_random_results.csv').to_csv(T/'native_random_resets.csv',index=False)
if __name__=='__main__':main()
