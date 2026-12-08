import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,itertools,time,json
import numpy as np
from run_helpers import emit,save
from prior import X,P,DEG,BANK,RATES,lse,estimate
SEEDS=list(range(61001,61065)); SCENARIOS=['clean','noisy','fixed-exceptions','context-exceptions','conditional-rule','stable-random','fresh-random']; ARMS=['closed','expanded-null','global-exceptions','context-exceptions','context-late']; CHECKS=[16,32,64,128]; STEPS=len(ARMS); TOTAL=len(SEEDS)*len(SCENARIOS)
E=np.array([0.,.1,.25,.4]); B,LOGPRIOR=BANK[3]; B=B.astype(float); GROUP=X[:,5].astype(bool)
LIMITS=['Synthetic six-bit world; supplied AND/XOR rule family (degree <=3, at most two terms), supplied binary context feature; no autonomous linguistic inference. Each scenario/seed has 32 disjoint support and 32 test keys. Four observations per support key, equal 128 paid observations. Early repeats each key consecutively, late cycles all keys. No adaptive queries.','Fixed exceptions are sampled independently per key (global .2, context .05/.4); latent labels are stable except fresh-random. Unseen independent exceptions are not inferable exactly. Conditional-rule is a degree-three structured rule, not an independently sampled exception. Observation errors are independent symmetric flips, .01 clean, .25 noisy, .05 exception worlds; these rates are not passed to learners. Base truth metric is meaningful only for rule worlds; fresh test is independent fair draw.','All exception-aware models integrate supplied discrete noise and exception rate grids, equal priors over grid entries, equal top-level structured/stable/fresh priors. Context feature supplied, not discovered. Context model has more parameters/compute; compare global/context with same rule bank and observations, context early/late only at partial budgets. Closed is narrower degree-2 fixed noise baseline. No calibration guarantee. Compare coverage and conditional error together; no selected predictions means risk undefined. Report paired seed differences; independent final seeds, no tuning on final.']
def make(seed,s):
 rng=np.random.default_rng(seed); train,test=np.split(rng.permutation(64),2); target=int(rng.choice(np.flatnonzero(DEG==(3 if s=='conditional-rule' else 2)))); base=P[target].copy(); truth=base.copy(); noise=.25 if s=='noisy' else .05 if s in ('fixed-exceptions','context-exceptions') else .01
 if s=='fixed-exceptions':truth^=(rng.random(64)<.2).astype(np.int8)
 if s=='context-exceptions':truth^=(rng.random(64)<np.where(GROUP,.4,.05)).astype(np.int8)
 if s in ('stable-random','fresh-random'):truth=rng.integers(0,2,64,dtype=np.int8)
 obs=truth[:,None]^(rng.random((64,4))<noise).astype(np.int8)
 if s=='fresh-random':obs=rng.integers(0,2,(64,4),dtype=np.int8)
 return train,test,base,truth,obs,target

def mixed(qs,ys,context):
 # Per-key shared latent bit, separate from per-observation label noise.
 c=np.bincount(qs,minlength=64); o=np.bincount(qs,weights=ys,minlength=64); z=c-o
 l1=o[None,:]*np.log1p(-RATES[:,None])+z[None,:]*np.log(RATES[:,None]);l0=z[None,:]*np.log1p(-RATES[:,None])+o[None,:]*np.log(RATES[:,None]);
 stable=lse(np.logaddexp(l1,l0).sum(1)-64*np.log(2)-np.log(len(RATES))); fresh=-len(qs)*np.log(2)
 # Integrate exception bit once per key; groups share a rate, not exception outcomes.
 with np.errstate(divide='ignore'):
  a=np.logaddexp(l0[:,None,:]+np.log1p(-E)[None,:,None],l1[:,None,:]+np.log(E)[None,:,None]); b=np.logaddexp(l1[:,None,:]+np.log1p(-E)[None,:,None],l0[:,None,:]+np.log(E)[None,:,None])
 # group likelihood by (noise, exception rate, rule), then combine rates.
 gs=[]
 for mask in (~GROUP,GROUP):
  gs.append(a[:,:,mask].sum(-1)[...,None]+(b-a)[:,:,mask]@B[:,mask].T)
 pairs=list(itertools.product(range(len(E)),repeat=2)) if context else [(i,i) for i in range(len(E))]
 logs=np.stack([gs[0][:,i,:]+gs[1][:,j,:] for i,j in pairs],axis=1)+LOGPRIOR[None,None,:]-np.log(len(RATES)*len(pairs))
 re=lse(logs); w=np.exp(logs-re); mass=np.exp(np.array([re,stable,fresh])-lse(np.array([re,stable,fresh])))
 by_pair=w.sum(0); base=by_pair.sum(0)@B; p=np.zeros(64)
 for row,(i,j) in zip(by_pair,pairs):
  ee=np.where(GROUP,E[j],E[i]); p+=ee*row.sum()+(1-2*ee)*(row@B)
 # For held-out keys, no per-key evidence, hence integrate independent flips.
 return mass[0]*p+(1-mass[0])*.5,mass[0]*base+(1-mass[0])*.5,mass

def metrics(p,b,mass,y,base,valid_base):
 p=np.clip(p,0,1);b=np.clip(b,0,1);pred=p>=.5;cor=pred==y;sel=np.maximum(p,1-p)>=.9
 return dict(correct=int(cor.sum()),total=len(y),selected_correct=int((cor&sel).sum()),selected_total=int(sel.sum()),base_correct=int(((b>=.5)==base).sum()) if valid_base else None,brier=float(np.mean((p-y)**2)),prediction=pred.astype(int).tolist(),probabilities=p.tolist(),base_probabilities=b.tolist(),mass=mass.tolist(),decision=int(np.argmax(mass)))

def world(seed,s,index=1,live=False):
 train,test,base,truth,obs,target=make(seed,s);order=np.random.default_rng(seed+9001).permutation(train).tolist(); early=[(q,j) for q in order for j in range(4)];late=[(q,j) for j in range(4) for q in order];valid=s not in ('stable-random','fresh-random');r=dict(seed=seed,scenario=s,status='complete',train=train.tolist(),test=test.tolist(),base=base.tolist(),truth=truth.tolist(),observations=obs.tolist(),target=target,policies={})
 for step,arm in enumerate(ARMS,1):
  schedule=late if arm=='context-late' else early;qs=[q for q,j in schedule];ys=[int(obs[q,j]) for q,j in schedule];rows=[]
  for n in CHECKS:
   if arm in ('closed','expanded-null'):
    p,m=estimate(qs[:n],ys[:n],'closed' if arm=='closed' else 'expanded');b=p
   else:p,b,m=mixed(qs[:n],ys[:n],arm!='global-exceptions')
   rows.append(dict(budget=n,metrics=metrics(p[test],b[test],m,truth[test],base[test],valid)))
  r['policies'][arm]=dict(queries=[list(z) for z in schedule],responses=ys,rows=rows)
  if live:emit('LAB_PROGRESS',dict(step=step,steps=STEPS))
 m=r['policies']['context-exceptions']['rows'][-1]['metrics'];r['tests']=dict(final=dict(groups=dict(all=dict(exact=m['correct'],total=m['total']))))
 if live:emit('LAB_LIVE',dict(run=index,step=STEPS,phase='final',metrics={'accuracy':dict(correct=m['correct'],total=m['total']),'base':dict(correct=m['base_correct'] or 0,total=m['total'] if valid else 0),'selective':dict(correct=m['selected_correct'],total=m['selected_total']),'coverage':dict(correct=m['selected_total'],total=m['total'])}))
 return r

def validate(r):
 train=set(r['train']);test=r['test'];valid=r['scenario'] not in ('stable-random','fresh-random');assert len(train)==len(test)==32 and not train.intersection(test)
 for a,v in r['policies'].items():
  assert len(v['queries'])==128 and len(set(map(tuple,v['queries'])))==128 and all(q in train and j in range(4) for q,j in v['queries']);assert v['responses']==[r['observations'][q][j] for q,j in v['queries']]
  for n,row in zip(CHECKS,v['rows']):
   m=row['metrics'];p=np.array(m['probabilities']);b=np.array(m['base_probabilities']);mass=np.array(m['mass']);assert row['budget']==n and np.isfinite(p).all() and np.isfinite(b).all() and np.all((p>=0)&(p<=1)) and abs(mass.sum()-1)<1e-9;assert metrics(p,b,mass,np.array(r['truth'])[test],np.array(r['base'])[test],valid)==m
 json.dumps(r,allow_nan=False)
def run(path):
 t=time.monotonic();r=dict(version='kural-ve-istisna-1',experiment='Kural ve İstisna',state='running',config=dict(seeds=SEEDS,scenarios=SCENARIOS,arms=ARMS,checkpoints=CHECKS,noise_rates=RATES.tolist(),exception_rates=E.tolist(),limitations=LIMITS),runs=[])
 try:
  for i,(seed,s) in enumerate(itertools.product(SEEDS,SCENARIOS),1):
   emit('LAB_RUN',dict(index=i,total=TOTAL,arm=s,seed=seed));w=world(seed,s,i,True);validate(w);r['runs'].append(w)
   if i==1 or i%16==0:save(path,r)
  r['state']='complete'
 except KeyboardInterrupt:r['state']='stopped';raise
 except Exception as e:r['state']='error';r['error']=repr(e);raise
 finally:r['elapsed_seconds']=time.monotonic()-t;save(path,r)
def self_test():
 for s in SCENARIOS:
  w=world(100,s);validate(w)
  a=w['policies']['context-exceptions']['rows'][-1]['metrics'];b=w['policies']['context-late']['rows'][-1]['metrics'];assert np.allclose(a['probabilities'],b['probabilities']) and np.allclose(a['mass'],b['mass'])
 # Explicit single-key marginal check: a stable latent exception is integrated once.
 p,b,m=mixed([0,0,0,0],[1,1,1,1],False);assert np.isfinite(p).all() and abs(m.sum()-1)<1e-9
 print('7 worlds / 35 policies / 140 checkpoints; final schedule equivalence OK')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--output');p.add_argument('--self-test',action='store_true');a=p.parse_args()
 if a.self_test:self_test()
 elif a.output and a.steps==STEPS:run(a.output)
 else:raise SystemExit('Expected --output and --steps 5')
