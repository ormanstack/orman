"""Integrated learner candidate; no application data, no network; simulated feedback."""
from base import *
DOMAINS=('digits','wine','iris','breast'); SEEDS=tuple(range(14001,14006)); STEPS=32
ARMS=('random','uncertain','verify','bounded','linear','no_replay')
TOTAL=len(DOMAINS)*len(SEEDS)*len(ARMS)
NAME='Öğrenmenin Bütünleşmesi'
import base
base.STEPS=STEPS
LIMIT='Known class anchors supplied by oracle at each wave; simulated 20% noisy labels and perfect independent verification; repeated benchmark datasets, not external validation or text understanding. Each wave has 2 trusted examples/class, 16 noisy questions and 4 verification queries; methods use the same count but can query different examples. Validation known-only rejection threshold is not proof of open-world safety. Replay buffer uses observed labels; trusted examples are retained except in no_replay.'
def experiment(arm,seed,data):
 x,y,tr,va,te,cl,old,new,*_=data; rng=np.random.default_rng(seed+101); obs={}; trusted=set(); history=[]; allasked=set(); waves=[]
 # fixed error outcome for each item, shared across arms. No test labels used to query.
 nr=np.random.default_rng(seed+102); noisy=y.copy(); flip=nr.random(len(y))<.2
 for i in np.flatnonzero(flip):noisy[i]=nr.choice(cl[cl!=y[i]])
 # fixed scaling fit solely on first-wave clean anchors
 initial=choose(y,tr,old,2,np.random.default_rng(seed+103)); z=scale(x,initial)
 def predict(idx):
  ids=np.array(sorted(obs),int); labels=np.array([obs[i] for i in ids]); cs=np.unique(labels)
  # Do not admit classes not yet introduced; feedback with such a label is held for verification.
  ids=ids[np.isin(labels,active)];labels=np.array([obs[i] for i in ids]);cs=np.unique(labels)
  proto=np.stack([z[ids[labels==c]].mean(0) for c in cs]);dist=distances(z[idx],proto)
  if arm=='linear':
   m=Model(z.shape[1],len(active),0,seed+120+len(waves)); rr=np.random.default_rng(seed+121+len(waves)); ly=np.searchsorted(active,labels)
   for _ in range(80):
    q=rr.choice(len(ids),32,replace=True);m.update(z[ids[q]],ly[q])
   pred=active[m.predict(z[idx])]
  else:pred=cs[dist.argmin(1)]
  return pred,dist
 def risk(dist):
  s=np.sort(dist,axis=1);return s[:,0] if s.shape[1]==1 else s[:,0]/np.maximum(s[:,1],1e-12)
 for stage,added in enumerate((old,new)):
  active=np.sort(old if stage==0 else cl)
  if stage and arm=='no_replay':obs.clear();trusted.clear()
  anchors=initial if stage==0 else choose(y,tr,added,2,np.random.default_rng(seed+104)); anchors=list(map(int,anchors))
  for i in anchors:obs[i]=int(y[i]);trusted.add(i);allasked.add(i)
  pool=np.array([i for i in tr if y[i] in added and i not in allasked],int)
  asked=[]
  for j in range(16):
   if not len(pool):raise ValueError('insufficient query pool')
   if arm=='random':pos=int(rng.integers(len(pool)))
   else:
    _,dd=predict(pool);pos=int(np.argmax(risk(dd)))
   i=int(pool[pos]);pool=np.delete(pool,pos);allasked.add(i);obs[i]=int(noisy[i]);asked.append(i)
  wrong_before=sum(obs[i]!=y[i] for i in asked); verified=[]
  for j in range(4):
   cand=np.array([i for i in asked if i not in verified],int)
   if arm in ('random','uncertain'):i=int(rng.choice(cand))
   else:
    # leave-one-out neighbor disagreement; unseen-class labels get priority
    ids=np.array(sorted(obs),int);dd=distances(z[cand],z[ids]);dd[cand[:,None]==ids[None,:]]=np.inf
    near=ids[np.argsort(dd,axis=1)[:,:min(5,len(ids)-1)]]; bad=np.mean(np.array([[obs[q] for q in row] for row in near])!=np.array([obs[q] for q in cand])[:,None],axis=1);bad+=np.array([obs[q] not in active for q in cand]);i=int(cand[np.argmax(bad)])
   obs[i]=int(y[i]);trusted.add(i);verified.append(i)
  wrong_after=sum(obs[i]!=y[i] for i in asked)
  if arm in ('bounded','linear','no_replay'):
   # retain trusted labels first; remaining slots by seeded order, no test information
   for c in active:
    ids=[i for i in sorted(obs) if obs[i]==c]; keep=sorted(ids,key=lambda i:(i not in trusted,i))[:8]
    for i in ids:
     if i not in keep:del obs[i];trusted.discard(i)
   for i in list(obs):
    if obs[i] not in active:del obs[i];trusted.discard(i)
  v=va[np.isin(y[va],active)]; tp=te[np.isin(y[te],active)];p,dd=predict(tp);m=score(p,y[tp]);
  wave=dict(stage=stage,anchors=anchors,queries=asked,verified=verified,wrong_before=int(wrong_before),wrong_after=int(wrong_after),memory=len(obs),observations=[[int(i),int(obs[i])] for i in sorted(obs)],metrics=m,test=tp.tolist())
  if stage==0:
   _,dv=predict(v);threshold=float(np.quantile(risk(dv),.9));pall,dt=predict(te);reject=risk(dt)>threshold;known=np.isin(y[te],active);pr=np.where(reject,-1,pall);truth=np.where(known,y[te],-1);wave.update(reject_metrics=score(pr,truth),threshold=threshold,unknown_recall=float(reject[~known].mean()),known_false_rejection=float(reject[known].mean()))
  else:
   ot=te[np.isin(y[te],old)];nt=te[np.isin(y[te],new)];wave.update(old_after=score(predict(ot)[0],y[ot]),new_after=score(predict(nt)[0],y[nt]));
  waves.append(wave);progress((stage+1)*16)
 return dict(metrics=waves[-1]['metrics'],waves=waves,forgetting=waves[0]['metrics']['macro']-waves[1]['old_after']['macro'],unknown_recall=waves[0]['unknown_recall'],known_false_rejection=waves[0]['known_false_rejection'],wrong_after=sum(w['wrong_after'] for w in waves),memory=waves[-1]['memory'],query_budget=sum(len(w['anchors'])+len(w['queries'])+len(w['verified']) for w in waves),old_after=waves[-1]['old_after']['macro'],new_after=waves[-1]['new_after']['macro'])
def main(output):
 start=time.monotonic();report=dict(state='running',display_name=NAME,version='integrated-learning-1',config=dict(domains=DOMAINS,seeds=SEEDS,arms=ARMS,steps=STEPS,limitations=LIMIT,research_kind='yeni',based_on=['ten-query','ten-correction','ten-memory','ten-balance','ten-capacity','ten-reject']),datasets={},runs=[],completed_runs=0,failed_runs=0,collect_reads=0,collect_writes=0,brain_writes=0);save(output,report)
 for domain in DOMAINS:
  for seed in SEEDS:
   data=split(domain,seed);report['datasets'][f'{domain}-{seed}']=data[-1]
   for arm in ARMS:
    i=len(report['runs'])+1;t=time.monotonic();emit('LAB_RUN',index=i,total=TOTAL,method=arm,seed=seed,domain=domain,guided=False,label=f'{NAME} · {domain} · {arm}')
    try:
     r=experiment(arm,seed,data);m=r['metrics'];r.update(status='complete',tests={'novel':{'groups':{'all':{'exact':m['exact'],'total':m['total']}}}})
    except Exception as e:r=dict(status='failed',error=f'{type(e).__name__}: {e}',traceback=traceback.format_exc());report['failed_runs']+=1
    r.update(domain=domain,seed=seed,arm=arm,method=arm,seconds=time.monotonic()-t);report['runs'].append(r);report['completed_runs']=i;save(output,report);emit('LAB_SAVED')
 fields=('forgetting','unknown_recall','known_false_rejection','wrong_after','memory','query_budget','old_after','new_after'); summary={}
 for dom in DOMAINS:
  summary[dom]={}
  for a in ARMS:
   rows=[r for r in report['runs'] if r['status']=='complete' and (r['domain'],r['arm'])==(dom,a)];result={}
   for k in ('macro',)+fields:
    vals=[r['metrics']['macro'] if k=='macro' else r[k] for r in rows];result[k]=dict(mean=float(np.mean(vals)) if vals else None,std=float(np.std(vals)) if vals else None,n=len(vals),seed_values=vals)
   summary[dom][a]=result
 report.update(state='complete',summary=summary,all_runs_successful=not report['failed_runs'],seconds=time.monotonic()-start);save(output,report);emit('LAB_SAVED')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('model',choices=['fresh']);p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--output',required=True);a=p.parse_args();assert a.steps==STEPS;main(a.output)
