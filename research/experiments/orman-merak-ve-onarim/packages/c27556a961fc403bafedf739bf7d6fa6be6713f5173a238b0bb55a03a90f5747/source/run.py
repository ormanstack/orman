"""Three linked tests: learned relation banks, synthesized queries with transferred reliability, revision."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,itertools,json,time,tempfile
import numpy as np
import relations as R
from run_helpers import emit,save
S,A,P=R.S,R.A,R.P
SEEDS=list(range(151000,151128)); SCENARIOS=R.SCENARIOS; TOTAL=len(SEEDS)*len(SCENARIOS); STEPS=4
POLICIES=['random','entropy','disagreement-fixed','disagreement-learned','disagreement-shuffled','disagreement-no-library']
REPAIRS=['fixed','global','pair-local','adaptive']
PRIMARY=[('noise','query','disagreement-learned','random'),('noise','query','disagreement-learned','entropy'),('ambiguous','query','disagreement-learned','disagreement-fixed'),('noise','query','disagreement-learned','disagreement-shuffled'),('sparse','query','disagreement-learned','disagreement-no-library'),('exceptions','repair','adaptive','global'),('novel','repair','adaptive','fixed')]

def normalize(x,axis=-1):return x/np.maximum(x.sum(axis=axis,keepdims=True),1e-30)
def entropy(x):return -(x*np.log(np.maximum(x,1e-30))).sum(-1)
def posterior(logw):return normalize(np.exp(logw-np.max(logw,axis=-1,keepdims=True)))
def likelihood(z,acc):return acc*z+(1-acc)*(1-z)/(S-1)
def bank(b,p,obs,macros=None):
 b=R.adapt(b,obs); c=np.einsum('gpsv,gpvy->gpsy',b[:,R.aa],b[:,R.bb]);d=R.probs(p)
 z=np.where((p.sum(-1)>0)[...,None],.5*c+.5*d,c)
 if macros is not None:
  for g,j in zip(*np.where(macros>=0)):
   k=int(macros[g,j]);z[g,j]=np.eye(S) if k==0 else b[g,k+1]
 z=z.reshape(len(z),P*S,S);return np.concatenate([.99*z+.01/S,np.full((1,P*S,S),1/S)])
def teacher(r,y,ch,acc,unknown):
 if r.random()<unknown[ch]:return -1
 if r.random()<acc[ch]:return int(y)
 return int((y+r.integers(1,S))%S)
def fit_channel(cal):
 # Unknown is not a negative label. Smooth finite samples using explicit shared priors.
 counts=np.zeros((3,3),int)
 for ch,y,a in cal:counts[ch,0]+=1;counts[ch,1]+=a<0;counts[ch,2]+=a==y
 return (counts[:,2]+4)/(counts[:,0]-counts[:,1]+5),(counts[:,1]+1)/(counts[:,0]+10),counts

def simulate(z,prior,allowed,answers,channels,acc,unk,policy,rng,truth,test,budget=24):
 logw=np.log(prior);available=allowed.copy();trace=[];early=None
 ac=acc[channels];u=unk[channels];obsprob=likelihood(z,ac[None,:,None]);h_cond=entropy(obsprob)
 for step in range(budget):
  w=posterior(logw);mix=w@obsprob.reshape(len(w),-1);mix=mix.reshape(P*S,S)
  if policy=='random':q=int(rng.choice(np.flatnonzero(available)))
  else:
   h=entropy(mix)
   val=h if policy=='entropy' else (1-u)*(h-w@h_cond)
   q=int(np.argmax(np.where(available,val,-np.inf)))
  available[q]=False;y=int(answers[q]);trace.append([q,y]);
  if y>=0:logw+=np.log(np.maximum(obsprob[:,q,y],1e-30))
  if step==11:early=(posterior(logw)@z[:,test].reshape(len(w),-1)).reshape(-1,S).argmax(-1)
 return trace,early

def repair(z,prior,trace,test,channels,acc):
 # Online predictive comparison; local updates are scoped to the observed ordered pair.
 # All models use identical traces and never see held-out states.
 g=np.log(prior);local=np.tile(g,(P,1));mode=np.zeros(2);counts=np.zeros(P,int)
 for q,y in trace:
  if y<0:continue
  j=q//S;l=likelihood(z[:,q,y],acc[channels[q]])
  wg=posterior(g);wl=posterior(local[j]);mode+=np.log(np.maximum([wg@l,wl@l],1e-30))
  g+=np.log(np.maximum(l,1e-30));local[j]+=np.log(np.maximum(l,1e-30));counts[j]+=1
 globalp=np.einsum('g,gqs->qs',posterior(g),z[:,test]);fixed=np.einsum('g,gqs->qs',prior,z[:,test]);localp=np.einsum('qg,gqs->qs',posterior(local[test//S]),z[:,test]);w=posterior(mode)
 return {'fixed':fixed.argmax(-1),'global':globalp.argmax(-1),'pair-local':localp.argmax(-1),'adaptive':(w[0]*globalp+w[1]*localp).argmax(-1)},w.tolist(),counts.tolist()

def one(seed,sc,index,progress):
 rng=np.random.default_rng(seed+907);c,p,types,tt,truth,obs,goal=R.make_world(seed,sc);groups=R.cluster(c);lc,lp=R.bank(c,p,groups);b=R.probs(lc);macros,conf=R.discover(lc,lp)
 if progress:emit('LAB_RUN',dict(index=index,total=TOTAL,arm=sc,seed=seed));emit('LAB_PROGRESS',dict(step=1,steps=STEPS))
 y=np.asarray([R.actual(t,goal)[0].reshape(-1) for t in truth]);channels=np.repeat(rng.permutation(np.arange(P))%3,S)
 # Source identities are observable; source reliability is not. Independently verified source answers are supplied only for calibration.
 ta=np.array([.98,.94,.88]) if sc=='clean' else np.array([.96,.58,.24]);tu=np.array([.02,.08,.12]) if sc=='clean' else np.array([.03,.20,.32]);perm=rng.permutation(3);ta=ta[perm];tu=tu[perm]
 cal=[]
 for i in range(2):
  for j in range(3):
   for q in rng.choice(np.flatnonzero(channels==j),16,replace=False):cal.append([j,int(y[i,q]),teacher(rng,y[i,q],j,ta,tu)])
 acc,unk,counts=fit_channel(cal);shuf=np.roll(np.arange(3),1)
 if progress:emit('LAB_PROGRESS',dict(step=2,steps=STEPS))
 records=[]
 for i in range(2,len(truth)):
  z=bank(b,lp,obs[i],macros);zn=bank(b,lp,obs[i]);prior=np.r_[.95*R.weights(b,obs[i]),.05]
  allowed=np.zeros(P*S,bool)
  for j in range(P):allowed[j*S+rng.choice(S,S//2,replace=False)]=True
  test=np.flatnonzero(~allowed);answers=np.full(P*S,-2,int)
  for q in np.flatnonzero(allowed):answers[q]=teacher(rng,y[i,q],channels[q],ta,tu)
  results={}; traces={};early_preds={}
  for pol in POLICIES:
   aa,uu=(np.full(3,.85),np.full(3,.10)) if pol=='disagreement-fixed' else (acc[shuf],unk[shuf]) if pol=='disagreement-shuffled' else (acc,unk)
   trace,early=simulate(zn if pol=='disagreement-no-library' else z,prior,allowed,answers,channels,aa,uu,pol,rng,y[i],test)
   traces[pol]=trace;early_preds[pol]=early.tolist();results[pol]=int((early==y[i,test]).sum())
  repairs,w,pc=repair(z,prior,traces['disagreement-learned'],test,channels,acc)
  records.append(dict(target=i,initial_observations=obs[i],prior=prior.tolist(),test=test.tolist(),truth=y[i,test].tolist(),query_answers=[[int(q),int(answers[q])] for q in np.flatnonzero(allowed)],traces=traces,query_predictions=early_preds,query_correct=results,repair_predictions={k:v.tolist() for k,v in repairs.items()},repair_correct={k:int((v==y[i,test]).sum()) for k,v in repairs.items()},repair_weights=w,repair_pair_counts=pc))
 if progress:emit('LAB_PROGRESS',dict(step=3,steps=STEPS))
 total=sum(len(t['test']) for t in records);q={k:sum(t['query_correct'][k] for t in records) for k in POLICIES};rp={k:sum(t['repair_correct'][k] for t in records) for k in REPAIRS}
 if progress:emit('LAB_PROGRESS',dict(step=4,steps=STEPS))
 return dict(seed=seed,scenario=sc,arm=sc,status='complete',learned_groups=groups,learned_profiles=b.round(7).tolist(),learned_macros=macros.tolist(),macro_confidence=conf.round(7).tolist(),calibration=cal,calibration_counts=counts.tolist(),estimated_accuracy=acc.tolist(),estimated_unknown=unk.tolist(),true_teacher_accuracy=ta.tolist(),true_teacher_unknown=tu.tolist(),query_channels=channels.tolist(),targets=records,query=q,repair=rp,total=total,tests={'final':{'groups':{'all':{'exact':rp['adaptive'],'total':total}}}})

def summarize(runs):
 rng=np.random.default_rng(918);agg=[];comparisons=[]
 for sc in SCENARIOS:
  rr=[r for r in runs if r['scenario']==sc]
  if not rr:continue
  for stage,arms in [('query',POLICIES),('repair',REPAIRS)]:
   for arm in arms:agg.append(dict(scenario=sc,stage=stage,arm=arm,exact=sum(r[stage][arm] for r in rr),total=sum(r['total'] for r in rr),accuracy=sum(r[stage][arm] for r in rr)/sum(r['total'] for r in rr)))
   for s,st,a,b in PRIMARY:
    if (s,st)!=(sc,stage):continue
    d=np.array([(r[stage][a]-r[stage][b])/r['total'] for r in rr]);lo,hi=np.quantile(d[rng.integers(len(d),size=(2000,len(d)))].mean(1),[.025,.975]);comparisons.append(dict(scenario=sc,stage=stage,a=a,b=b,n=len(d),difference=float(d.mean()),ci95=[float(lo),float(hi)],practical_positive=bool(d.mean()>=.03 and lo>0)))
 return dict(aggregates=agg,primary_comparisons=comparisons,decision='>=3 points and paired bootstrap 95% lower bound >0; unadjusted exploratory comparisons')

def run(path,plan=None,progress=True):
 start=time.monotonic();o=dict(version='merak-ve-onarim-1',display_name='Merak ve Onarım Zinciri',experiment='Merak ve Onarım Zinciri',state='running',config=dict(seeds=SEEDS,scenarios=SCENARIOS,policies=POLICIES,repairs=REPAIRS,primary=PRIMARY,query_budget=12,repair_budget=24,source_targets=2,test_targets=4,steps=STEPS),runs=[])
 try:
  for i,(seed,sc) in enumerate(plan if plan is not None else itertools.product(SEEDS,SCENARIOS),1):
   o['runs'].append(one(seed,sc,i,progress))
   if i%64==0:save(path,o)
  o['summary']=summarize(o['runs']);o['state']='complete'
 except BaseException as e:o['state']='error';o['error']=repr(e);raise
 finally:o['elapsed_seconds']=time.monotonic()-start;save(path,o)

def selftest():
 # Deterministic two-state likelihood and uninformative-question checks.
 p=np.eye(S);assert np.allclose(likelihood(p,1),p);assert np.allclose(likelihood(p,1/S),1/S)
 with tempfile.TemporaryDirectory() as d:
  f=os.path.join(d,'r.json');run(f,list(itertools.product([81,82],SCENARIOS)),False);o=json.load(open(f));assert len(o['runs'])==16 and o['state']=='complete'
  for r in o['runs']:
   for t in r['targets']:
    held=set(t['test']);available=dict(t['query_answers']);assert held.isdisjoint(available) and len(held)==len(available)==P*S//2
    y=np.array(t['truth']);assert set(t['traces'])==set(POLICIES)
    for k,trace in t['traces'].items():
     assert len(trace)==24 and len({q for q,a in trace})==24 and all(q in available and available[q]==a for q,a in trace)
     assert int((np.array(t['query_predictions'][k])==y).sum())==t['query_correct'][k]
    for k,pred in t['repair_predictions'].items():assert int((np.array(pred)==y).sum())==t['repair_correct'][k]
   for k in POLICIES:assert r['query'][k]==sum(t['query_correct'][k] for t in r['targets'])
   for k in REPAIRS:assert r['repair'][k]==sum(t['repair_correct'][k] for t in r['targets'])
 print('16 worlds / 96 query-policy + 64 repair comparisons; split, trace, and raw score checks passed')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--output');p.add_argument('--self-test',action='store_true');a=p.parse_args()
 if a.self_test:selftest()
 elif a.output and a.steps==STEPS:run(a.output)
 else:raise SystemExit('Expected --steps 4 --output path')
