"""Contextual task grounding -> relation propagation -> proposed relations and active questions."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,itertools,json,math,tempfile,time
import numpy as np
from world import make,V,C,K,N,SCENARIOS
from run_helpers import emit,save
SEEDS=range(110000,110128);TOTAL=len(SEEDS)*len(SCENARIOS);STEPS=3
ARMS=['local','pooled','contextual','null-observations','extra-one','extra-both','structured','structured-shuffled','structured-global','structured-local','questions-random','questions-active']
LIMITS=['Synthetic opaque expression IDs, supplied context IDs, task IDs and candidate action sets. Not natural Turkish, not independent category discovery. Equivalence means same discrete task in a specified context, not unrestricted synonymy.','Local likelihood assumes a fixed observation reliability; graph equality/inequality compatibility and pair candidate space are engineered. Approximate loopy BP can be miscalibrated, particularly on correlated observations.','Structured hints are synthetic noisy teacher judgments; extra-one matches number of records; extra-both matches endpoints but uses twice as many records. Neither matches information in bits. Selection uses only base observations, shared across comparisons.','Global intervention deliberately expands contextual edges across contexts, so edge count differs; tests the risk of an unconditional equivalence policy, not a matched compute comparison. Shuffled labels preserve label counts, not truth.','Held pair tests are balanced and sampled by evaluator; balanced accuracy and Brier conditional on that sample, not real-world prevalence. Task prediction is evaluated on designated weak-support nodes. Query candidates predefined; active selection not autonomous natural-language question generation.','Questions share candidate pool and pre-generated teacher answers, but active and random may query different pairs. No actual Collect/Pool data or user files are read. Seed-level paired bootstrap conditional on generator, no multiplicity adjustment.']

def norm(p):return p/np.maximum(p.sum(-1,keepdims=True),1e-30)
def local(rows):
 log=np.zeros((N,K))
 for i,cs in rows:
  log[i]+=math.log(.15);log[i,cs]+=math.log(.85/.15)
 return norm(np.exp(log-log.max(1,keepdims=True)))
def pooled(rows):
 p=local([(v*C+c,cs) for i,cs in rows for v in [i//C] for c in range(C)])
 return p

def sharing(p):
 # Estimate cross-context agreement from strong-support anchor expressions, no hidden labels.
 a=p[:12*C].reshape(12,C,K);agreements=[np.mean((a[:,i]*a[:,j]).sum(1)) for i,j in itertools.combinations(range(C),2)]
 # Conservative shrinkage; same-task potential relative to chance.
 return float(np.clip((np.mean(agreements)-1/K)*K/(K-1),0,.85))

def infer(p, hints=(), transfer=0., globalize=False, iterations=8):
 edges=[]
 if transfer>0:
  for v in range(V):
   for a,b in itertools.combinations(range(C),2):edges.append((v*C+a,v*C+b,1+(K-1)*transfer,1-transfer))
 for a,b,y in hints:
  # Noise-aware equality or inequality observation. Ratios rather than hard constraints.
  weight=(.90,.10) if y else (.10,.90)
  if globalize:
   for c in range(C):edges.append((a//C*C+c,b//C*C+c,*weight))
  else:edges.append((a,b,*weight))
 if not edges:return p.copy()
 # Combine repeated factors, especially in globalized arm.
 unique={}
 for a,b,x,y in edges:
  key=tuple(sorted((a,b)));old=unique.get(key,(1.,1.));ratio=np.clip((old[0]/old[1])*(x/y),1e-5,1e5);unique[key]=(ratio,1.)
 e=list(unique.items());a=np.array([k[0] for k,w in e]);b=np.array([k[1] for k,w in e]);x=np.array([w[0] for k,w in e])[:,None];y=np.array([w[1] for k,w in e])[:,None]
 src=np.r_[a,b];dst=np.r_[b,a];x=np.concatenate([x,x]);y=np.concatenate([y,y]);n=len(a);rev=np.r_[np.arange(n,2*n),np.arange(n)]
 msg=np.full((2*n,K),1/K);lp=np.log(np.maximum(p,1e-30))
 for _ in range(iterations):
  incoming=lp.copy();np.add.at(incoming,dst,np.log(np.maximum(msg,1e-30)));cav=incoming[src]-np.log(np.maximum(msg[rev],1e-30));q=norm(np.exp(cav-cav.max(1,keepdims=True)));new=norm(y+(x-y)*q);msg=.35*msg+.65*new
 incoming=lp.copy();np.add.at(incoming,dst,np.log(np.maximum(msg,1e-30)));return norm(np.exp(incoming-incoming.max(1,keepdims=True)))

def eqprob(p,pairs):return (p[pairs[:,0]]*p[pairs[:,1]]).sum(1)
def questions(p,hints,t,pool,answers,r,active,budget=12):
 used=[];h=list(hints);initial=infer(p,h,t);cur=initial
 # batch of 3, recompute from actual answers at each round, never sees unqueried answers.
 for _ in range(budget//3):
  ids=np.array([i for i in range(len(pool)) if i not in used]);pr=eqprob(cur,pool[ids]);pr=np.clip(pr,1e-9,1-1e-9);entropy=-pr*np.log(pr)-(1-pr)*np.log1p(-pr)
  selected=ids[np.argsort(-entropy,kind='stable')[:3]] if active else r.choice(ids,3,replace=False)
  for i in selected:
   a,b=pool[i];h.append((int(a),int(b),int(answers[i])));used.append(int(i))
  cur=infer(p,h,t)
 return cur,used,h[len(hints):]

def metrics(pred,conf,truth,groups,pp,labels):
 out={}
 for g,ix in groups.items():
  ix=np.asarray(ix,dtype=int);ok=pred[ix]==truth[ix];hi=conf[ix]>=.8;out[g]=dict(exact=int(ok.sum()),total=len(ix),high=int(hi.sum()),high_wrong=int((hi&~ok).sum()),brier_sum=float(((conf[ix]-ok)**2).sum()))
 hit=(pp>=.5)==labels;out['relations']=dict(exact=int(hit.sum()),total=len(labels),tp=int(((pp>=.5)&labels).sum()),positive=int(labels.sum()),tn=int(((pp<.5)&~labels).sum()),negative=int((~labels).sum()),brier_sum=float(((pp-labels)**2).sum()))
 return out

def one(seed,s,index=1,progress=False):
 if progress:emit('LAB_RUN',dict(index=index,total=TOTAL,arm=s,seed=seed))
 d=make(seed,s);base=d['base'];p=local(base);t=sharing(p);h=d['hints'];r=np.random.default_rng(seed+772);pairs=d['testpairs'];truth=d['truth'];labels=truth[pairs[:,0]]==truth[pairs[:,1]];results={}
 def record(a,q):
  pred=q.argmax(1);conf=q.max(1);pp=eqprob(q,pairs);results[a]=dict(predictions=pred.tolist(),confidence=conf.tolist(),relation_probability=pp.tolist(),groups=metrics(pred,conf,truth,d['groups'],pp,labels))
 record('local',p);record('pooled',pooled(base));record('contextual',infer(p,transfer=t));perm=r.permutation(len(base));null=local([(a,base[j][1]) for (a,_),j in zip(base,perm)]);record('null-observations',infer(null,transfer=sharing(null)))
 if progress:emit('LAB_PROGRESS',dict(step=1,steps=STEPS))
 record('extra-one',infer(local(base+d['extra_one']),transfer=t));record('extra-both',infer(local(base+d['extra_both']),transfer=t));record('structured',infer(p,h,t));shuffled=r.permutation([y for _,_,y in h]);record('structured-shuffled',infer(p,[(a,b,int(y)) for (a,b,_),y in zip(h,shuffled)],t));record('structured-global',infer(p,h,t,True));record('structured-local',infer(p,h))
 if progress:emit('LAB_PROGRESS',dict(step=2,steps=STEPS))
 selections={}
 for name,active in [('questions-random',False),('questions-active',True)]:
  q,used,answered=questions(p,h,t,d['querypool'],d['question_answers'],r,active);record(name,q);selections[name]=dict(indices=used,answers=answered)
 if progress:emit('LAB_PROGRESS',dict(step=3,steps=STEPS))
 m=results['questions-active']['groups']['all'];return dict(seed=seed,scenario=s,arm=s,status='complete',truth=truth.tolist(),groups=d['groups'],testpairs=pairs.tolist(),relation_truth=labels.astype(int).tolist(),base_count=len(base),structured=h,extra_one_count=len(d['extra_one']),extra_both_count=len(d['extra_both']),sharing=t,question_selections=selections,arms=results,tests=dict(final=dict(groups=dict(all=dict(exact=m['exact'],total=m['total'])))))

COMPARISONS=[('contextual','local'),('contextual','pooled'),('contextual','null-observations'),('structured','contextual'),('structured','extra-one'),('structured','extra-both'),('structured','structured-shuffled'),('structured','structured-global'),('structured','structured-local'),('questions-active','questions-random'),('questions-active','structured')]
PRIMARY=[('sparse','all','structured','extra-one'),('contextual','shifted','structured','structured-global'),('combined','all','questions-active','questions-random'),('contextual','relations','structured','contextual')]
def summarize(runs):
 agg=[];pairs=[];r=np.random.default_rng(55)
 for s in SCENARIOS:
  rs=[x for x in runs if x['scenario']==s]
  if not rs:continue
  for g in ('all','default','shifted','relations'):
   for a in ARMS:
    ms=[x['arms'][a]['groups'][g] for x in rs];v={k:sum(m[k] for m in ms) for k in ms[0]};agg.append(dict(scenario=s,group=g,arm=a,**v,accuracy=v['exact']/max(1,v['total']),mean_brier=v['brier_sum']/max(1,v['total'])))
   for a,b in COMPARISONS:
    ds=np.array([(x['arms'][a]['groups'][g]['exact']-x['arms'][b]['groups'][g]['exact'])/x['arms'][a]['groups'][g]['total'] for x in rs if x['arms'][a]['groups'][g]['total']]);
    if not len(ds):continue
    lo,hi=np.quantile(ds[r.integers(len(ds),size=(5000,len(ds)))].mean(1),[.025,.975]);pairs.append(dict(scenario=s,group=g,comparison=a+'-minus-'+b,n_seeds=len(ds),difference=float(ds.mean()),ci95=[float(lo),float(hi)],primary=(s,g,a,b) in PRIMARY,practical_positive=bool(ds.mean()>=.03 and lo>0)))
 return dict(aggregates=agg,paired_seed_bootstrap=pairs,conclusion='Birincil karşılaştırmalar önceden kayıtlı. Pratik katkı +3 puan ve alt CI >0; diğer sonuçlar keşifsel. Eşli seed ortalamaları ve havuzlanmış oranlar ayrı. Brier, güven ve eşdeğerlik hatalarını ayrıca incele.')

def run(path,plan=None,progress=True):
 start=time.monotonic();o=dict(version='anlamin-baglari-1',display_name='Anlamın Bağları Vardiyası',experiment='Anlamın Bağları Vardiyası',state='running',config=dict(seeds=list(SEEDS),scenarios=SCENARIOS,arms=ARMS,steps=STEPS,primary=PRIMARY,limitations=LIMITS,question_budget=12),runs=[])
 try:
  for i,(seed,s) in enumerate(plan if plan is not None else itertools.product(SEEDS,SCENARIOS),1):
   o['runs'].append(one(seed,s,i,progress))
   if i%64==0:save(path,o)
  o['summary']=summarize(o['runs']);o['state']='complete'
 except BaseException as e:o['state']='error';o['error']=repr(e);raise
 finally:o['elapsed_seconds']=time.monotonic()-start;save(path,o)

def selftest():
 with tempfile.TemporaryDirectory() as t:
  path=os.path.join(t,'r.json');run(path,list(itertools.product([17,18],SCENARIOS)),False);o=json.load(open(path));assert len(o['runs'])==12 and o['state']=='complete'
  for x in o['runs']:
   d=make(x['seed'],x['scenario']);truth=np.array(x['truth']);labels=np.array(x['relation_truth'],bool);assert len(d['hints'])==len(d['extra_one'])==48 and len(d['extra_both'])==96
   train={tuple(h[:2]) for h in d['hints']};pool={tuple(p) for p in d['querypool']};test={tuple(p) for p in d['testpairs']};assert not(train&pool or train&test or pool&test);assert set(x['arms'])==set(ARMS)
   for a,v in x['arms'].items():assert v['groups']==metrics(np.array(v['predictions']),np.array(v['confidence']),truth,x['groups'],np.array(v['relation_probability']),labels)
   for a,q in x['question_selections'].items():assert len(set(q['indices']))==12 and all(tuple(row[:2])==tuple(d['querypool'][i]) and row[2]==d['question_answers'][i] for i,row in zip(q['indices'],q['answers']))
   assert np.allclose(infer(local(d['base'])),local(d['base']))
  print('12 worlds, 144 arm evaluations; disjoint pair sets, matched budgets, question answers and raw metrics verified.')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--output');p.add_argument('--self-test',action='store_true');a=p.parse_args()
 if a.self_test:selftest()
 elif a.output and a.steps==STEPS:run(a.output)
 else:raise SystemExit('Expected --steps 3 --output path')
