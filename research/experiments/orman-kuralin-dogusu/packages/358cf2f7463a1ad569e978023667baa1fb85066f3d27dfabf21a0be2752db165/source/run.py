import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,itertools,time,json,math
import numpy as np
from run_helpers import emit,save
SEEDS=list(range(58001,58065)); SCENARIOS=['linear','quadratic','cubic','cubic-noisy','hidden-random']; ARMS=['fixed-small','staged-random','staged-active','full-random','full-active','memorize']; CHECKS=[0,4,8,16,32]; TOTAL=len(SEEDS)*len(SCENARIOS);STEPS=len(ARMS)
X=np.array(list(itertools.product(range(2),repeat=7)),dtype=np.int8)
# Expressions are XORs of at most two distinct conjunctions of visible features.
# Empty conjunction is 1; empty XOR is 0. This DSL is supplied, not invented.
TERMS=[()] + [t for d in range(1,4) for t in itertools.combinations(range(7),d)]
T=np.array([X[:,t].prod(1) if t else np.ones(len(X),dtype=np.int8) for t in TERMS],dtype=np.int8)
EXPRS=[()]+[(i,) for i in range(len(T))]+list(itertools.combinations(range(len(T)),2))
DEG=np.array([max((len(TERMS[i]) for i in e),default=0) for e in EXPRS]); DEG=np.maximum(DEG,1)
def build(level):
 ids=np.flatnonzero(DEG<=level); P=np.array([np.bitwise_xor.reduce(T[list(EXPRS[i])],axis=0) if EXPRS[i] else np.zeros(len(X),dtype=np.int8) for i in ids],dtype=np.int8)
 # equal prior mass for each degree class, then uniform inside class
 w=np.array([1/(level*np.sum(DEG[ids]==DEG[i])) for i in ids]);return ids,P,w

def ent(p):
 p=np.clip(p,1e-15,1-1e-15);return -p*np.log(p)-(1-p)*np.log1p(-p)
def posterior(P,w,qs,ys,noise):
 errors=np.count_nonzero(P[:,qs]!=np.array(ys)[None,:],axis=1) if qs else np.zeros(len(P),dtype=int)
 l=np.log(w)+errors*np.log(noise)+(len(qs)-errors)*np.log1p(-noise);l-=l.max();p=np.exp(l);return p/p.sum(),int(errors.min())
def tail(n,k,p):return sum(math.comb(n,i)*p**i*(1-p)**(n-i) for i in range(k,n+1))
def make(seed,scenario):
 rng=np.random.default_rng(seed);perm=rng.permutation(len(X));train=perm[:64];test=perm[64:];degree={'linear':1,'quadratic':2,'cubic':3,'cubic-noisy':3,'hidden-random':3}[scenario]; candidates=np.flatnonzero(DEG==degree); target=int(rng.choice(candidates)); expr=EXPRS[target];truth=np.bitwise_xor.reduce(T[list(expr)],axis=0) if expr else np.zeros(len(X),dtype=np.int8)
 noise=.12 if scenario=='cubic-noisy' else 0.; obs=truth.copy();obs^=(rng.random(len(X))<noise).astype(np.int8); test_truth=truth.copy()
 if scenario=='hidden-random':
  # No stable visible rule: independent fair hidden bit for every observation and test.
  obs^=rng.integers(0,2,len(X),dtype=np.int8);test_truth^=rng.integers(0,2,len(X),dtype=np.int8)
 return train,test,target,truth,obs,test_truth,noise

def metrics(probs,truth,test):
 p=probs[test];y=truth[test];pred=(p>=.5).astype(np.int8);ok=pred==y;sel=np.maximum(p,1-p)>=.9
 return dict(correct=int(ok.sum()),total=len(y),exact=int(ok.all()),selected_correct=int((ok&sel).sum()),selected_total=int(sel.sum()),brier=float(np.mean((p-y)**2)),predictions=pred.tolist(),probabilities=p.tolist())

def world(seed,scenario,index,live=True):
 train,test,target,truth,obs,tt,noise=make(seed,scenario);r=dict(seed=seed,scenario=scenario,status='complete',train=train.tolist(),test=test.tolist(),target=target,truth=truth.tolist(),test_truth=tt.tolist(),observations=obs.tolist(),policies={})
 for step,arm in enumerate(ARMS,1):
  rng=np.random.default_rng(seed+70000);qs=[];ys=[];rows=[];expansions=[];level=3 if arm.startswith('full') else 1; ids,P,w=build(level);fit_noise=.12 if scenario=='cubic-noisy' else .02 # supplied noise assumption, intentionally misspecified in hidden world
  def estimate():
   nonlocal level,ids,P,w
   if arm=='memorize':
    p=np.full(len(X),(sum(ys)+1)/(len(ys)+2));p[qs]=ys;return p,0,0,False
   while True:
    post,err=posterior(P,w,qs,ys,fit_noise)
    # Clean visible worlds: contradiction. Noisy world: conservative binomial tail.
    conflict=err>0 if scenario!='cubic-noisy' else tail(len(qs),err,fit_noise)<.05
    if arm.startswith('staged') and conflict and level<3:
     level+=1;ids,P,w=build(level);expansions.append({'at':len(qs),'level':level});continue
    return np.clip(post@P,0.,1.),err,len(P),bool(conflict)
  for b in CHECKS:
   while len(qs)<b:
    probs,err,n,conflict=estimate(); available=np.array([i for i in train if i not in qs],dtype=int)
    if arm.endswith('active') or arm=='fixed-small':
     scores=ent(probs[available]);q=int(rng.choice(available[np.isclose(scores,scores.max(),rtol=0,atol=1e-10)]))
    else:q=int(rng.choice(available))
    qs.append(q);ys.append(int(obs[q]))
   probs,err,n,conflict=estimate();m=metrics(probs,tt,test);rows.append(dict(budget=b,level=level if arm!='memorize' else 0,hypotheses=n,min_errors=err,conflict=conflict,metrics=m))
  r['policies'][arm]=dict(rows=rows,queries=qs,responses=ys,expansions=expansions)
  if live:emit('LAB_PROGRESS',dict(step=step,steps=STEPS))
 m=r['policies']['staged-active']['rows'][-1]['metrics'];r['tests']=dict(final=dict(groups=dict(all=dict(exact=m['correct'],total=m['total']))))
 if live:emit('LAB_LIVE',dict(run=index,step=STEPS,phase='final',metrics={'generalization':dict(correct=m['correct'],total=m['total']),'exact':dict(correct=m['exact'],total=1),'confidence':dict(correct=m['selected_correct'],total=m['selected_total']),'expansion':dict(correct=int(bool(r['policies']['staged-active']['expansions'])),total=1)}))
 return r

def validate(r):
 train=set(r['train']);test=np.array(r['test']);assert not train.intersection(test) and len(train)==len(test)==64
 for a,p in r['policies'].items():
  qs=p['queries'];assert len(set(qs))==len(qs)==32 and set(qs)<=train;assert p['responses']==[r['observations'][q] for q in qs]
  for b,row in zip(CHECKS,p['rows']):
   assert b==row['budget'];m=row['metrics'];probs=np.zeros(len(X));probs[test]=m['probabilities'];assert np.all((probs>=0)&(probs<=1));assert metrics(probs,np.array(r['test_truth']),test)==m
  assert all(e['level'] in (2,3) and 1<=e['at']<=32 for e in p['expansions'])
 json.dumps(r,allow_nan=False)
LIMITS=['Synthetic binary-feature world, 7 features explicitly supplied. Learner constructs expressions using supplied XOR/AND grammar, at most two monomials, degrees 1–3. No natural Turkish or autonomous invention of primitives. Full arm gets all expressions at outset. Staged generates larger expression banks on observed contradiction; no new grammar.', '64 independent seeds repeated across five scenarios. Training/test disjoint input combinations, 64 each; 32 unique queries maximum, equal query cost but unequal compute/memory. Noise assumption supplied in noisy condition; clean likelihood numerical 0.02, hidden world misspecified. Hidden-random outcome is independent fair bit per observation/test, not a learnable rule; confident predictions on it are a failure, exact-world chance negligible. No explicit abstain action, only threshold diagnostics.', 'Active selection predictive entropy; with common known symmetric observation noise this ranks information about deterministic functions identically. Expansion uses clean contradiction or binomial tail <0.05 for noisy condition, heuristic not calibrated for adaptive minimum error. Staged may expand incorrectly or too slowly. No claim of unbounded hypothesis discovery. Fixed-small uses active selection. Memorize uses empirical marginal for unseen inputs.', 'Primary: staged-active vs fixed-small on held-out accuracy at 16 queries in quadratic+cubic; staged-active vs staged-random at 8 in same scenarios; staged-active vs full-active at 16 on linear/quadratic/cubic; hidden-random confidence coverage and selected error. Seed-cluster paired bootstrap, 10000 resamples, unadjusted descriptive intervals; no tuning on final. Full exact means all 64 held-out labels correct, not proof on arbitrary domain.']
def run(path,seeds=SEEDS,scenarios=SCENARIOS):
 t=time.monotonic();total=len(seeds)*len(scenarios);r=dict(version='kuralin-dogusu-1',experiment='Kuralın Doğuşu',state='running',config=dict(seeds=seeds,scenarios=scenarios,arms=ARMS,checkpoints=CHECKS,terms=[list(x) for x in TERMS],expressions=[list(x) for x in EXPRS],limitations=LIMITS),runs=[])
 try:
  for i,(seed,scenario) in enumerate(itertools.product(seeds,scenarios),1):
   emit('LAB_RUN',dict(index=i,total=total,arm=scenario,seed=seed));w=world(seed,scenario,i);validate(w);r['runs'].append(w)
   if i==1 or i%8==0:save(path,r)
  r['state']='complete'
 except KeyboardInterrupt:r['state']='stopped';raise
 except Exception as e:r['state']='error';r['error']=repr(e);raise
 finally:r['elapsed_seconds']=time.monotonic()-t;save(path,r)
def self_test():
 for s in SCENARIOS:
  w=world(101,s,1,False);validate(w)
 assert len(np.unique(build(3)[1],axis=0))==len(EXPRS)
 print('5 worlds, 30 policies, 150 checkpoints; split, observations, metrics and unique expressions verified.')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--output');p.add_argument('--self-test',action='store_true');a=p.parse_args()
 if a.self_test:self_test()
 elif a.output and a.steps==STEPS:run(a.output)
 else:raise SystemExit('Expected --output and --steps 6')
