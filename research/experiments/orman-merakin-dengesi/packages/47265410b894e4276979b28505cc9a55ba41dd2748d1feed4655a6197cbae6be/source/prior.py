import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,itertools,time,json
import numpy as np
from run_helpers import emit,save
SEEDS=list(range(59001,59065)); SCENARIOS=['clean','noisy','outside','stable-random','fresh-random','exceptions']; ARMS=['closed','null-only','repeat-aware','repeat-aware-late','expanded']; CHECKS=[8,16,32,48,64]; RATES=np.array([.01,.12,.25,.4]); TOTAL=len(SEEDS)*len(SCENARIOS);STEPS=len(ARMS)
X=np.array(list(itertools.product(range(2),repeat=6)),dtype=np.int8)
TERMS=[()] + [t for d in range(1,4) for t in itertools.combinations(range(6),d)]
T=np.array([X[:,t].prod(1) if t else np.ones(len(X),dtype=np.int8) for t in TERMS],dtype=np.int8)
EXPRS=[()]+[(i,) for i in range(len(T))]+list(itertools.combinations(range(len(T)),2))
DEG=np.array([max((len(TERMS[i]) for i in e),default=0) for e in EXPRS]); DEG=np.maximum(DEG,1)
P=np.array([np.bitwise_xor.reduce(T[list(e)],axis=0) if e else np.zeros(len(X),dtype=np.int8) for e in EXPRS],dtype=np.int8)
BANK={level:(P[DEG<=level],np.log(np.array([1/(level*np.sum(DEG==d)) for d in DEG[DEG<=level]]))) for level in (2,3)}

def lse(x):
 m=np.max(x);return float(m+np.log(np.exp(x-m).sum()))
def make(seed,scenario):
 rng=np.random.default_rng(seed);perm=rng.permutation(64);train=perm[:32];test=perm[32:];ids=np.flatnonzero(DEG==(3 if scenario=='outside' else 2));target=int(rng.choice(ids));truth=P[target].copy();noise=.25 if scenario=='noisy' else .01
 if scenario=='stable-random':truth=rng.integers(0,2,64,dtype=np.int8)
 if scenario=='exceptions':
  # A fixed subset of input keys has its output flipped. No exception flags exposed.
  truth[rng.choice(64,12,replace=False)]^=1
 obs=truth[:,None]^ (rng.random((64,2))<noise).astype(np.int8)
 if scenario=='fresh-random':obs=rng.integers(0,2,(64,2),dtype=np.int8);truth=rng.integers(0,2,64,dtype=np.int8)
 return train,test,truth,obs,target

def schedules(train,seed):
 rng=np.random.default_rng(seed+9999);order=rng.permutation(train).tolist();return {'early':[(q,j) for q in order for j in (0,1)],'late':[(q,j) for j in (0,1) for q in order]}

def estimate(qs,ys,arm):
 level=3 if arm=='expanded' else 2;bank,prior=BANK[level]; errors=np.count_nonzero(bank[:,qs]!=np.array(ys)[None,:],axis=1);n=len(qs)
 if arm=='closed':
  logs=prior+errors*np.log(.01)+(n-errors)*np.log(.99);w=np.exp(logs-lse(logs));return w@bank,np.array([1.,0.,0.])
 # Evidence integrated over equal prior discrete noise rates and rule degrees.
 logs=prior[None,:]-np.log(len(RATES))+errors[None,:]*np.log(RATES[:,None])+(n-errors[None,:])*np.log1p(-RATES[:,None]); rule_ev=lse(logs);w=np.exp(logs-rule_ev); rule_p=w.sum(0)@bank
 # Each key has its own independent latent fair bit. Observations can be noisy.
 counts=np.bincount(qs,minlength=64);ones=np.bincount(qs,weights=ys,minlength=64);zeros=counts-ones
 a=ones[None,:]*np.log1p(-RATES[:,None])+zeros[None,:]*np.log(RATES[:,None]);b=zeros[None,:]*np.log1p(-RATES[:,None])+ones[None,:]*np.log(RATES[:,None]);stable_ev=lse((np.logaddexp(a,b)-np.log(2)).sum(1)-np.log(len(RATES)));fresh_ev=-n*np.log(2)
 logs=np.array([rule_ev,stable_ev,fresh_ev]);
 if arm=='null-only':logs[1]=-np.inf
 mass=np.exp(logs-lse(logs));p=mass[0]*rule_p+(mass[1]+mass[2])*.5
 return p,mass

def metrics(p,mass,y):
 p=np.clip(p,0,1);pred=p>=.5;correct=pred==y;sel=np.maximum(p,1-p)>=.9
 return dict(correct=int(correct.sum()),total=len(y),selected_correct=int((correct&sel).sum()),selected_total=int(sel.sum()),exact=int(correct.all()),brier=float(np.mean((p-y)**2)),prediction=pred.astype(int).tolist(),probabilities=p.tolist(),mass=mass.tolist(),decision=int(np.argmax(mass)))

def world(seed,scenario,index,live=True):
 train,test,truth,obs,target=make(seed,scenario);sch=schedules(train,seed);r=dict(seed=seed,scenario=scenario,status='complete',train=train.tolist(),test=test.tolist(),truth=truth.tolist(),observations=obs.tolist(),target=target,policies={})
 for step,arm in enumerate(ARMS,1):
  schedule=sch['late' if arm=='repeat-aware-late' else 'early'];qs=[q for q,j in schedule];ys=[int(obs[q,j]) for q,j in schedule];rows=[]
  for b in CHECKS:
   p,mass=estimate(qs[:b],ys[:b],arm);rows.append(dict(budget=b,metrics=metrics(p[test],mass,truth[test])))
  r['policies'][arm]=dict(queries=[list(z) for z in schedule],responses=ys,rows=rows)
  if live:emit('LAB_PROGRESS',dict(step=step,steps=STEPS))
 m=r['policies']['expanded']['rows'][-1]['metrics'];target_class={'clean':0,'noisy':0,'outside':0,'stable-random':1,'fresh-random':2,'exceptions':1}[scenario];r['tests']=dict(final=dict(groups=dict(all=dict(exact=m['correct'],total=m['total']))))
 if live:emit('LAB_LIVE',dict(run=index,step=STEPS,phase='final',metrics={'accuracy':dict(correct=m['correct'],total=m['total']),'selective':dict(correct=m['selected_correct'],total=m['selected_total']),'coverage':dict(correct=m['selected_total'],total=m['total']),'type':dict(correct=int(m['decision']==target_class),total=1)}))
 return r

def validate(r):
 train=set(r['train']);test=r['test'];assert len(train)==len(test)==32 and not train.intersection(test)
 for a,v in r['policies'].items():
  assert len(v['queries'])==64 and len(set(map(tuple,v['queries'])))==64 and all(q in train and j in (0,1) for q,j in v['queries']);assert v['responses']==[r['observations'][q][j] for q,j in v['queries']]
  for b,row in zip(CHECKS,v['rows']):
   assert row['budget']==b;m=row['metrics'];p=np.array(m['probabilities']);mass=np.array(m['mass']);assert np.isfinite(p).all() and np.all((p>=0)&(p<=1)) and abs(mass.sum()-1)<1e-9 and np.all(mass>=0);assert metrics(p,mass,np.array(r['truth'])[test])==m
 json.dumps(r,allow_nan=False)
LIMITS=['Synthetic six-bit world. Visible rule bank supplied: XOR of at most two conjunctions, degree <=2 or <=3. No autonomous feature/primitive discovery or Turkish claim. Exceptions are mixed rule and 12 fixed flips; class 1 (stable unexplained) is an operational target, not proof of no possible rule. Outside rules are degree 3 and included only in expanded bank. Fresh outcomes independent fair; stable random fixed input labels and 1% observation noise; noise rates not supplied per world. Clean has 1% observation noise, noisy 25%, test labels clean except fresh random.','Equal 64 paid observations, 32 training and 32 disjoint test keys. Two observations per training key; early interleaves, late sees all 32 before repeats. Same schedules for other arms. No adaptive query selection. Structured prior equal by degree and discrete symmetric noise levels; class priors equal over enabled classes. No calibration guarantee. Stable/fresh models predict .5 on unseen keys; structured predictions target latent clean labels, not future noisy observations. Exception world is not explicitly modeled as rule+exceptions; expected stable-unexplained diagnostic is only a convention.','Primary comparisons: final selected risk and coverage in fresh/stable random (closed vs repeat-aware); type decision at 16 and 32 in fresh/stable (early vs late); outside final accuracy and risk (expanded vs repeat-aware); clean/noisy accuracy and coverage cost of null mixture (closed vs repeat-aware); report exception failures separately. Paired seed bootstrap, descriptive intervals, no tuning on final. Class inference may fail, especially with limited observations or rule mismatch. Different bank sizes and compute budgets. No live brain or storage changes.']
def run(path,seeds=SEEDS,scenarios=SCENARIOS):
 t=time.monotonic();total=len(seeds)*len(scenarios);r=dict(version='bilginin-siniri-1',experiment='Bilginin Sınırı',state='running',config=dict(seeds=seeds,scenarios=scenarios,arms=ARMS,checkpoints=CHECKS,noise_rates=RATES.tolist(),limitations=LIMITS),runs=[])
 try:
  for i,(seed,scenario) in enumerate(itertools.product(seeds,scenarios),1):
   emit('LAB_RUN',dict(index=i,total=total,arm=scenario,seed=seed));w=world(seed,scenario,i);validate(w);r['runs'].append(w)
   if i==1 or i%8==0:save(path,r)
  r['state']='complete'
 except KeyboardInterrupt:r['state']='stopped';raise
 except Exception as e:r['state']='error';r['error']=repr(e);raise
 finally:r['elapsed_seconds']=time.monotonic()-t;save(path,r)
def self_test():
 for s in SCENARIOS:validate(world(101,s,1,False))
 # On a repeated single key, stable model favors matching outcomes over alternating ones.
 _,same=estimate([0,0],[1,1],'repeat-aware');_,diff=estimate([0,0],[1,0],'repeat-aware');assert same[1]/same[2]>diff[1]/diff[2]
 assert len(np.unique(P,axis=0))==len(P)
 print('6 worlds, 30 policies, 150 checkpoints validated; repeated evidence and unique rule bank checked.')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--output');p.add_argument('--self-test',action='store_true');a=p.parse_args()
 if a.self_test:self_test()
 elif a.output and a.steps==STEPS:run(a.output)
 else:raise SystemExit('Expected --output and --steps 5')
