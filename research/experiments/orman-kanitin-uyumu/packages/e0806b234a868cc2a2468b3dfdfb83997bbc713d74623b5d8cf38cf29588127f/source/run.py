"""Model adequacy under ambiguous, correlated and out-of-family evidence."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,itertools,json,math,time
import numpy as np
from run_helpers import emit,save
X=np.array(list(itertools.product((0,1),repeat=7)),dtype=np.int8)
A=np.concatenate([(X@X.T)%2,1-(X@X.T)%2],axis=0).astype(np.int8)
PAIRS=[(0,1),(2,3),(4,5)]
B=np.concatenate([A^(X[:,i]*X[:,j]) for i,j in PAIRS],axis=0)
H=np.concatenate([A,B],axis=0); N=len(A)
SEEDS=range(83000,83096); SCENARIOS=['clean','noisy','exact-copy','partial-copy','random-sources','random-truth','quadratic-known','quadratic-outside','two-interactions']; ANCHORS=[0,4,8]; ARMS=['closed','closed-null','expanded','expanded-null']; CHECK=[4,8,16,32]; TOTAL=len(SEEDS)*len(SCENARIOS)*len(ANCHORS); STEPS=len(ARMS)
# Shared likelihood: discrete rate prior, uniform over each source rate; exact copy model with prior .25.
RATES=np.array([.05,.2,.35,.5,.65,.8,.95]); LR=np.log(RATES); LG=np.log1p(-RATES)
PATS=np.array(list(itertools.product((0,1),repeat=3)),dtype=np.int8)
GRIDS={n:np.array(list(itertools.product(RATES,repeat=n))) for n in (2,3)}
def logsumexp(a,axis=None):
 return np.logaddexp.reduce(a,axis=axis)
# log likelihood marginal of a fixed rule, given source errors
TABLE=np.zeros((33,33))
for n in range(33):
 for e in range(n+1):TABLE[n,e]=logsumexp(e*LR+(n-e)*LG)-math.log(len(RATES))
# For random latent label per item, condition on shared rates, then integrate rates jointly.
NULL={}
for copy,cols in [(False,[0,1,2]),(True,[0,2])]:
 g=GRIDS[len(cols)];p=PATS[:,cols];p0=np.prod(np.where(p[None,:,:]==1,g[:,None,:],1-g[:,None,:]),axis=2);p1=np.prod(np.where(p[None,:,:]==0,g[:,None,:],1-g[:,None,:]),axis=2)
 NULL[copy]=np.log((p0+p1)/2)
CONFIG={'clean':([.05,.05,.05],0),'noisy':([.2,.35,.2],0),'exact-copy':([.8,.8,.2],1),'partial-copy':([.8,.8,.2],.65),'random-sources':([.5,.5,.5],0),'random-truth':([.05,.2,.2],0),'quadratic-known':([.2,.35,.2],0),'quadratic-outside':([.2,.35,.2],0),'two-interactions':([.2,.35,.2],0)}
def world(seed,s):
 rng=np.random.default_rng(seed); perm=rng.permutation(len(X)); gold,pool,test=perm[:8],perm[8:40],perm[40:]; h=int(rng.integers(N)); truth=A[h].copy(); family='affine'
 if s=='random-truth':truth=rng.integers(0,2,len(X),dtype=np.int8);family='random'
 if s=='quadratic-known':
  j=int(rng.integers(len(PAIRS)));truth=B[j*N+h].copy();family='quadratic-known'
 if s=='quadratic-outside':truth^=X[:,0]*X[:,6];family='outside'
 if s=='two-interactions':truth^=(X[:,0]*X[:,1])^(X[:,2]*X[:,3]);family='outside'
 rates,copy=CONFIG[s];err=(rng.random((32,3))<rates).astype(np.int8);cp=rng.random(32)<copy;err[cp,1]=err[cp,0]; obs=truth[pool,None]^err
 return dict(gold=gold,pool=pool,test=test,truth=truth[test],gold_truth=truth[gold],obs=obs,family=family,rates=rates,copy_probability=copy)
def likelihood(w,n,k):
 p=H[:,w['pool'][:n]];o=w['obs'][:n];e=(p[:,:,None]!=o[None,:,:]).sum(1);l=TABLE[n,e];counts=np.bincount(o@np.array([4,2,1]),minlength=8)
 fixed=l.sum(1)+math.log(.75);null=logsumexp(NULL[False]@counts)-math.log(len(NULL[False]))+math.log(.75)
 if np.all(o[:,0]==o[:,1]):
  fixed=np.logaddexp(fixed,l[:,[0,2]].sum(1)+math.log(.25));null=np.logaddexp(null,logsumexp(NULL[True]@counts)-math.log(len(NULL[True]))+math.log(.25))
 if k:fixed=np.where(np.all(H[:,w['gold'][:k]]==w['gold_truth'][:k],axis=1),fixed,-np.inf)
 null-=k*math.log(2)
 return fixed,null

def post(w,n,k):
 fixed,null=likelihood(w,n,k);out={};
 for arm in ARMS:
  expanded=arm.startswith('expanded');allow=arm.endswith('null');z=fixed[:len(H) if expanded else N].copy();z[:N]-=math.log(N)
  if expanded:z[:N]+=math.log(.5);z[N:]+=math.log(.5)-math.log(len(B))
  if allow:z+=math.log(.75);lnull=null+math.log(.25)
  else:lnull=-np.inf
  den=np.logaddexp(logsumexp(z),lnull)
  if not np.isfinite(den): # no rule fits clean anchors: no confident extrapolation, explicitly record contradiction
   out[arm]=(np.full(len(w['test']),.5),0.,True);continue
  pn=float(np.exp(lnull-den));q=np.exp(z-den);p=q@H[:len(z),w['test']]+.5*pn;p=np.clip(p,0,1);p=np.where(np.abs(p-.5)<1e-12,.5,p)
  out[arm]=(p,pn,False)
 return out

def metric(w,n,k,arm,result):
 p,pn,contr=result;y=w['truth'];v=(p>=.5).astype(int);ok=v==y;sel=np.maximum(p,1-p)>=.9
 return dict(budget=n,anchor_calls=k,source_calls=n*3,correct=int(ok.sum()),total=len(y),selected_total=int(sel.sum()),selected_correct=int((sel&ok).sum()),brier=float(np.mean((p-y)**2)),null_mass=pn,contradiction=contr,predictions=v.tolist(),probabilities=p.tolist())
def one(seed,s,k,index=1,live=False):
 w=world(seed,s);r=dict(seed=seed,scenario=s,anchors=k,arm=f'{s}-{k}',status='complete',data={j:v.tolist() if isinstance(v,np.ndarray) else v for j,v in w.items()},arms={a:dict(rows=[]) for a in ARMS});
 if live:emit('LAB_RUN',dict(index=index,total=TOTAL,arm=f'{s}-{k}',seed=seed))
 assert not(set(w['test'])&set(np.r_[w['gold'],w['pool']]))
 for i,n in enumerate(CHECK,1):
  for a,result in post(w,n,k).items():
   m=metric(w,n,k,a,result);p=np.array(m['probabilities']);v=np.array(m['predictions']);ok=v==w['truth'];sel=np.maximum(p,1-p)>=.9
   assert np.all(np.isfinite(p)) and np.array_equal(v,p>=.5) and m['correct']==ok.sum() and m['selected_correct']==(sel&ok).sum() and m['selected_total']==sel.sum() and np.isclose(m['brier'],np.mean((p-w['truth'])**2));r['arms'][a]['rows'].append(m)
  if live:emit('LAB_PROGRESS',dict(step=i,steps=STEPS))
 m=r['arms']['expanded-null']['rows'][-1];b=r['arms']['closed']['rows'][-1];r['tests']=dict(final=dict(groups=dict(all=dict(exact=m['correct'],total=m['total']))))
 if live:emit('LAB_LIVE',dict(run=index,step=STEPS,phase='final',metrics={j:dict(correct=c,total=t) for j,c,t in [('expanded',m['correct'],m['total']),('closed',b['correct'],b['total']),('coverage',m['selected_total'],m['total']),('falseaccept',m['selected_total']-m['selected_correct'],m['selected_total'])] if t}))
 return r

def run(path,plan=None,live=True):
 t=time.monotonic();r=dict(version='kanitin-uyumu-1',experiment='Kanıtın Uyumu',display_name='Kanıtın Uyumu',state='running',config=dict(seeds=list(SEEDS),scenarios=SCENARIOS,anchors=ANCHORS,arms=ARMS,checkpoints=CHECK,deadline_seconds=None,limitations=['Affine bank 256, supplied quadratic bank 768 (three interactions). Null = independent equiprobable labels; not proof no learnable rule. Unknown quadratic or two interactions outside both banks.','Three sources; fixed discrete rate prior, candidate graph independent or exact copy. Partial copying outside likelihood. No real Turkish, all binary synthetic. Zero gold anchors has theoretical sign symmetry.','Equal observations and anchor budgets within comparison; anchors clean and fixed order; model search compute and priors differ. Final held-out inputs excluded from all support and anchors. Seed paired across scenarios and budgets. Null has .25 prior, expanded divides structured mass evenly across banks. Contradictory closed bank emits .5 fallback; contradiction separately recorded.']),runs=[])
 try:
  for i,(seed,s,k) in enumerate(plan if plan is not None else itertools.product(SEEDS,SCENARIOS,ANCHORS),1):
   r['runs'].append(one(seed,s,k,i,live))
   if i%96==0:save(path,r)
  r['state']='complete'
 except BaseException as ex:r['state']='error';r['error']=repr(ex);raise
 finally:r['elapsed_seconds']=time.monotonic()-t;save(path,r)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--output');p.add_argument('--self-test',action='store_true');a=p.parse_args()
 if a.self_test:
  import tempfile
  with tempfile.TemporaryDirectory() as t:
   f=os.path.join(t,'r.json');run(f,list(itertools.product([123],SCENARIOS,ANCHORS)),False);r=json.load(open(f));assert r['state']=='complete' and len(r['runs'])==27
   for row in r['runs']:
    if row['anchors']==0:
     for arm in row['arms'].values():
      for m in arm['rows']:assert np.allclose(m['probabilities'],.5)
   print('27 worlds, 108 arms, 432 checkpoints; passed')
 elif a.output and a.steps==STEPS:run(a.output)
 else:raise SystemExit('Expected --steps 4 --output path')
