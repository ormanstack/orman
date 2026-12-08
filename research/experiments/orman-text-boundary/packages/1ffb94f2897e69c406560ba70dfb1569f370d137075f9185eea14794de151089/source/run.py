"""Open-set text learner; development-only calibration, held-out unknown classes."""
from base import *
import base
from text_data import download,features,unit
NAME='Bilginin Sınırı'; VERSION='text-boundary-1'; STEPS=100; base.STEPS=STEPS
SEEDS=tuple(range(16001,16006)); BUDGETS=(8,16)
ARMS=tuple(f'{rep}_{method}' for rep in ('char','hybrid') for method in ('margin','similarity','learned_reject'))
TOTAL=len(SEEDS)*len(BUDGETS)*len(ARMS)
BASED=['text-mini-proto','text-mini-unknown','integrated-unknown','ten-reject']
LIMIT='Same MASSIVE corpus as previous study, not independent external validation. Known and surrogate-unknown intent classes distinct from final unknown classes; surrogate examples only dev; final unknown not used for fitting or thresholds. Known dev split into fit and threshold sets. All methods target >=90% empirical acceptance on threshold set; actual test rejection may vary. Learned reject uses extra labeled surrogate dev data, not equal information budget. Intent discrimination not general semantics, natural dialogue, or safety. Fixed hashed text features; exact duplicate removal only. No personal data or continual learning.'

def evidence(x,a,y,ix):
 p=unit(np.stack([x[a[y==c]].mean(0) for c in range(len(np.unique(y)))]))
 z=x[ix]@p.T; s=np.sort(z,axis=1); ex=x[ix]@x[a].T
 per=np.stack([ex[:,y==c].max(1) for c in range(p.shape[0])],axis=1); ss=np.sort(per,axis=1)
 return z.argmax(1),np.stack([s[:,-1],s[:,-1]-s[:,-2],ss[:,-1],ss[:,-1]-ss[:,-2]],axis=1)

def learned(f,labels,cal,test):
 mu=f.mean(0);sd=np.maximum(f.std(0),1e-6);q=(f-mu)/sd
 weights=np.where(labels==1,.5/max(1,(labels==1).sum()),.5/max(1,(labels==0).sum()))
 w=np.zeros(q.shape[1]);b=0.
 for i in range(STEPS):
  v=1/(1+np.exp(-np.clip(q@w+b,-40,40)));err=(v-labels)*weights
  w-=.3*(q.T@err+.01*w);b-=.3*err.sum()
  if (i+1)%20==0:progress(i+1)
 return ((cal-mu)/sd)@w+b,((test-mu)/sd)@w+b,dict(mean=mu.tolist(),scale=sd.tolist(),weight=w.tolist(),bias=float(b))

def auc(scores,known):
 # rank-based Mann-Whitney with average ranks for ties
 order=np.argsort(scores);v=scores[order];r=np.empty(len(v));i=0
 while i<len(v):
  j=i+1
  while j<len(v) and v[j]==v[i]:j+=1
  r[order[i:j]]=(i+1+j)/2;i=j
 n=int(known.sum());m=len(known)-n
 return float((r[known].sum()-n*(n+1)/2)/(n*m))

def main(output):
 start=time.monotonic();report=dict(state='running',display_name=NAME,version=VERSION,config=dict(seeds=SEEDS,budgets=BUDGETS,arms=ARMS,limitations=LIMIT,research_kind='derinleştirme',based_on=BASED),datasets={},runs=[],completed_runs=0,failed_runs=0,collect_reads=0,collect_writes=0,brain_writes=0);save(output,report)
 try:
  emit('LAB_PROGRESS',step=0,steps=STEPS,loss=None,diagnostic=True)
  rows,source=download();assert source['turkish_sha256']=='7823b94a69fd1f249e06b3535e33dcf113ad0bb9493439bc2c9131552ac0ef29','Dataset revision differs from previous report';report['source']=source
  ids=np.array([r[0] for r in rows]);part=np.array([r[1] for r in rows]);lab=np.array([r[3] for r in rows]);wc=[features(r[2]) for r in rows];w=np.stack([a for a,b in wc]);c=np.stack([b for a,b in wc]);h=unit(np.concatenate([w,c],axis=1));tr=np.flatnonzero(part=='train');va=np.flatnonzero(part=='dev');te=np.flatnonzero(part=='test')
  eligible=np.array(sorted(k for k in set(lab) if (lab[tr]==k).sum()>=16 and (lab[va]==k).sum()>=4 and (lab[te]==k).sum()>=1));assert len(eligible)>=25
  for seed in SEEDS:
   rng=np.random.default_rng(seed);pick=rng.permutation(eligible);kn=np.sort(pick[:12]);proxy=np.sort(pick[12:24]);hidden=np.array(sorted(set(lab[te])-set(kn)-set(proxy)));assert len(hidden)>0
   pools=[rng.permutation(tr[lab[tr]==v])[:16] for v in kn];fit=[];cal=[]
   for v in kn:
    ix=rng.permutation(va[lab[va]==v]);n=len(ix)//2;fit.extend(ix[:n]);cal.extend(ix[n:])
   fit=np.array(fit,int);cal=np.array(cal,int);pr=va[np.isin(lab[va],proxy)];test=te[np.isin(lab[te],np.r_[kn,hidden])];truth=np.array([np.searchsorted(kn,v) if v in kn else -1 for v in lab[test]]);known=truth>=0
   assert not(set(fit)&set(cal) or set(pr)&set(fit) or set(pr)&set(cal));assert set(lab[test])==set(kn)|set(hidden);assert not(set(proxy)&set(lab[test]));assert known.any() and (~known).any()
   report['datasets'][str(seed)]=dict(known=kn.tolist(),surrogate_unknown=proxy.tolist(),final_unknown=hidden.tolist(),known_fit_ids=ids[fit].tolist(),known_calibration_ids=ids[cal].tolist(),surrogate_fit_ids=ids[pr].tolist(),test_ids=ids[test].tolist(),max_anchor_ids=[ids[p].tolist() for p in pools]);save(output,report)
   for b in BUDGETS:
    a=np.concatenate([p[:b] for p in pools]);y=np.repeat(np.arange(len(kn)),b)
    for arm in ARMS:
     i=len(report['runs'])+1;t=time.monotonic();emit('LAB_RUN',index=i,total=TOTAL,method=arm,seed=seed,domain='massive-tr',guided=False,label=f'{NAME} · {b} · {arm}')
     try:
      rep,method=arm.split('_',1);x=c if rep=='char' else h
      _,fc=evidence(x,a,y,cal);pred,ft=evidence(x,a,y,test);params=None
      if method=='learned_reject':
       _,ff=evidence(x,a,y,np.r_[fit,pr]);cs,ts,params=learned(ff,np.r_[np.ones(len(fit)),np.zeros(len(pr))],fc,ft)
      else:
       j=1 if method=='margin' else 0;cs=fc[:,j];ts=ft[:,j];progress(STEPS)
      threshold=float(np.sort(cs)[int(np.floor(.1*len(cs)))]);reject=ts<threshold;out=np.where(reject,-1,pred);m=score(pred[known],truth[known]);o=score(out,truth)
      r=dict(status='complete',metrics=m,open=dict(metrics=o,unknown_recall=float(reject[~known].mean()),known_false_rejection=float(reject[known].mean()),known_correct_accept=float(np.mean(out[known]==truth[known])),auroc=auc(ts,known),threshold=threshold,calibration_false_rejection=float(np.mean(cs<threshold)),calibration_scores=cs.tolist(),confidence=ts.tolist()),reject_model=params,anchor_ids=ids[a].tolist(),tests={'novel':{'groups':{'all':{'exact':m['exact'],'total':m['total']}}}})
     except Exception as e:r=dict(status='failed',error=str(e),traceback=traceback.format_exc());report['failed_runs']+=1
     r.update(domain='massive-tr',method=arm,arm=arm,seed=seed,budget=b,seconds=time.monotonic()-t);report['runs'].append(r);report['completed_runs']=i;save(output,report);emit('LAB_SAVED')
  summary={}
  for b in BUDGETS:
   summary[str(b)]={}
   for arm in ARMS:
    rr=[r for r in report['runs'] if r['status']=='complete' and r['arm']==arm and r['budget']==b];vals={k:[f(r) for r in rr] for k,f in [('macro',lambda r:r['metrics']['macro']),('unknown_recall',lambda r:r['open']['unknown_recall']),('known_false_rejection',lambda r:r['open']['known_false_rejection']),('known_correct_accept',lambda r:r['open']['known_correct_accept']),('auroc',lambda r:r['open']['auroc'])]};summary[str(b)][arm]={k:dict(mean=float(np.mean(v)) if v else None,std=float(np.std(v)) if v else None,n=len(v),seed_values=v) for k,v in vals.items()}
  report.update(state='complete',summary=summary,all_runs_successful=report['failed_runs']==0 and len(report['runs'])==TOTAL,seconds=time.monotonic()-start);save(output,report);emit('LAB_SAVED')
 except Exception as e:
  report.update(state='failed',error=str(e),traceback=traceback.format_exc(),all_runs_successful=False,seconds=time.monotonic()-start);save(output,report);emit('LAB_SAVED');raise
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('model',choices=['fresh']);p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--output',required=True);a=p.parse_args();assert a.steps==STEPS;main(a.output)
