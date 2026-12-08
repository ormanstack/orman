import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,itertools,time,json
import numpy as np
from prior import X,P,DEG,BANK,RATES
from run_helpers import emit,save
SEEDS=list(range(63001,63033)); SCENARIOS=['clean','noisy','fixed-exceptions','context-exceptions','conditional-rule','stable-random','fresh-random']; ARMS=['random','breadth','repeat','information','transfer']; CHECKS=[8,16,32,64]; TOTAL=len(SEEDS)*len(SCENARIOS); STEPS=len(ARMS)
B,LP=BANK[3]; GROUP=X[:,5].astype(bool)
PAIRS=[(0,0),(.1,.1),(.25,.25),(.4,.4),(.1,.4),(.4,.1)]
# Each hypothesis specifies rule, noise and exception rates. Latent label for each key is independent conditional on hypothesis.
blocks=[];noise=[];pri=[];types=[]
for r,e in itertools.product(RATES,PAIRS):
 ee=np.where(GROUP,e[1],e[0]);blocks.append((ee+(1-2*ee)*B).astype(np.float64));noise.extend([r]*len(B));pri.extend(np.exp(LP)/(3*len(RATES)*len(PAIRS)));types.extend([0]*len(B))
for r in RATES:blocks.append(np.full((1,64),.5));noise.append(r);pri.append(1/(3*len(RATES)));types.append(1)
blocks.append(np.full((1,64),.5));noise.append(.5);pri.append(1/3);types.append(2)
LATENT=np.concatenate(blocks);NOISE=np.array(noise);PRIOR=np.array(pri);TYPE=np.array(types);FRESH=TYPE==2
LIMITS=['Synthetic six-bit worlds, supplied AND/XOR bank and context bit. Same latent label model for all arms; rate grid is approximate and context rates not inferred from language. 32 support keys, 32 disjoint final keys, up to four observations per key; 64 paid observations per policy. No test key or test label used for question scoring.','Information maximizes mutual information with finite hypothesis index (including noise/exception rate); transfer maximizes expected reduction of Brier risk on OTHER support keys, with 0.05 times information gain as fixed tie/diagnostic term. This is proxy utility, not oracle test utility. Fresh outcomes independent. Stable unseen exceptions not exactly predictable. All policy scores are computed without future responses.','Compare risk and coverage at fixed confidence .9, Brier, accuracy, query diversity and repeat count at fixed budgets; no guarantee of calibrated selective risk. Compare paired seeds, report uncertainty. Transfer and information use more computation than static schedules; same observation budget, not wall-time or memory matched. No Turkish or deployed Brain claims.']
def make(seed,s):
 rng=np.random.default_rng(seed);train,test=np.split(rng.permutation(64),2);target=int(rng.choice(np.flatnonzero(DEG==(3 if s=='conditional-rule' else 2))));base=P[target].copy();truth=base.copy();n=.25 if s=='noisy' else .05 if s in ('fixed-exceptions','context-exceptions') else .01
 if s=='fixed-exceptions':truth^=(rng.random(64)<.2).astype(np.int8)
 if s=='context-exceptions':truth^=(rng.random(64)<np.where(GROUP,.4,.05)).astype(np.int8)
 if s in ('stable-random','fresh-random'):truth=rng.integers(0,2,64,dtype=np.int8)
 obs=truth[:,None]^(rng.random((64,4))<n).astype(np.int8)
 if s=='fresh-random':obs=rng.integers(0,2,(64,4),dtype=np.int8)
 return train,test,truth,obs

def entropy(p):
 p=np.clip(p,1e-15,1-1e-15);return -p*np.log2(p)-(1-p)*np.log2(1-p)
def update(w,l,q,y):
 z=l[:,q]; a=1-NOISE if y else NOISE; b=NOISE if y else 1-NOISE; likelihood=z*a+(1-z)*b;w=w*likelihood;w/=w.sum();l[:,q]=z*a/likelihood;l[FRESH,q]=.5;return w

def choose(arm,w,l,train,c,order,rng):
 available=train[c[train]<4]
 if arm=='random':return int(rng.choice(available))
 if arm=='breadth':return int(min(available,key=lambda q:(c[q],order[q])))
 if arm=='repeat':return int(min(available,key=lambda q:order[q]))
 # Probability of next noisy response conditional on hypothesis AND previous evidence for key.
 a=l[:,available]*(1-2*NOISE[:,None])+NOISE[:,None];mu=w@a;ig=entropy(mu)-w@entropy(a)
 if arm=='information':return int(available[np.argmax(ig)])
 # Exact one-step expected reduction in predictive squared error for different keys,
 # conditional independence within each hypothesis for different keys.
 proxy=train[c[train]==0];proxy=proxy if len(proxy)>1 else train
 targets=l[:,proxy];mean=w@targets;cov=(a*w[:,None]).T@targets-mu[:,None]*mean[None,:]
 mask=available[:,None]!=proxy[None,:];risk=((cov**2)*mask).sum(1)/np.maximum(mask.sum(1),1)/np.maximum(mu*(1-mu),1e-12)
 return int(available[np.argmax(risk+.05*ig)])
def metrics(p,y,w,queries):
 p=np.clip(p,0,1);pred=p>=.5;cor=pred==y;sel=np.maximum(p,1-p)>=.9
 return dict(correct=int(cor.sum()),total=len(y),selected_correct=int((cor&sel).sum()),selected_total=int(sel.sum()),brier=float(np.mean((p-y)**2)),probabilities=p.tolist(),mass=[float(w[TYPE==i].sum()) for i in range(3)],unique=len(set(queries)))
def world(seed,s,index=1,live=False):
 train,test,truth,obs=make(seed,s);order=np.argsort(np.random.default_rng(seed+1).permutation(64));r=dict(seed=seed,scenario=s,status='complete',train=train.tolist(),test=test.tolist(),truth=truth.tolist(),observations=obs.tolist(),policies={})
 for step,arm in enumerate(ARMS,1):
  rng=np.random.default_rng(seed+2);w=PRIOR.copy();l=LATENT.copy();c=np.zeros(64,int);qs=[];ys=[];rows=[]
  for n in range(1,CHECKS[-1]+1):
   q=choose(arm,w,l,train,c,order,rng);y=int(obs[q,c[q]]);c[q]+=1;qs.append(q);ys.append(y);w=update(w,l,q,y)
   if n in CHECKS:rows.append(dict(budget=n,metrics=metrics(w@l[:,test],truth[test],w,qs)))
  r['policies'][arm]=dict(queries=qs,responses=ys,rows=rows)
  if live:emit('LAB_PROGRESS',dict(step=step,steps=STEPS))
 m=r['policies']['transfer']['rows'][-1]['metrics'];r['tests']=dict(final=dict(groups=dict(all=dict(exact=m['correct'],total=m['total']))))
 if live:emit('LAB_LIVE',dict(run=index,step=STEPS,phase='final',metrics={'accuracy':dict(correct=m['correct'],total=m['total']),'selective':dict(correct=m['selected_correct'],total=m['selected_total']),'coverage':dict(correct=m['selected_total'],total=m['total']),'diversity':dict(correct=m['unique'],total=32)}))
 return r
def validate(r):
 assert len(set(r['train']))==len(set(r['test']))==32 and not set(r['train'])&set(r['test']);y=np.array(r['truth'])[r['test']]
 for v in r['policies'].values():
  c={};assert len(v['queries'])==len(v['responses'])==64
  for q,a in zip(v['queries'],v['responses']):
   assert q in r['train'] and c.get(q,0)<4 and a==r['observations'][q][c.get(q,0)];c[q]=c.get(q,0)+1
  for n,row in zip(CHECKS,v['rows']):
   m=row['metrics'];p=np.array(m['probabilities']);pred=p>=.5;sel=np.maximum(p,1-p)>=.9;assert row['budget']==n and np.all((p>=0)&(p<=1)) and abs(sum(m['mass'])-1)<1e-9;assert m['correct']==sum(pred==y) and m['selected_total']==sum(sel) and m['selected_correct']==sum((pred==y)&sel) and abs(m['brier']-np.mean((p-y)**2))<1e-12 and m['unique']==len(set(v['queries'][:n]))
 json.dumps(r,allow_nan=False)
def run(path):
 t=time.monotonic();r=dict(version='merakin-dengesi-1',experiment='Merakın Dengesi',state='running',config=dict(seeds=SEEDS,scenarios=SCENARIOS,arms=ARMS,checkpoints=CHECKS,limitations=LIMITS),runs=[])
 try:
  for i,(seed,s) in enumerate(itertools.product(SEEDS,SCENARIOS),1):
   emit('LAB_RUN',dict(index=i,total=TOTAL,arm=s,seed=seed));v=world(seed,s,i,True);validate(v);r['runs'].append(v)
   if i==1 or i%8==0:save(path,r)
  r['state']='complete'
 except KeyboardInterrupt:r['state']='stopped';raise
 except Exception as e:r['state']='error';r['error']=repr(e);raise
 finally:r['elapsed_seconds']=time.monotonic()-t;save(path,r)
def self_test():
 assert abs(PRIOR.sum()-1)<1e-10
 w=PRIOR.copy();l=LATENT.copy();w=update(w,l,0,1);assert np.all(l[FRESH,0]==.5) and abs(w.sum()-1)<1e-10
 for s in ('clean','context-exceptions','fresh-random'):validate(world(123,s))
 print('3 worlds, 15 policies, 60 checkpoints validated')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--output');p.add_argument('--self-test',action='store_true');a=p.parse_args()
 if a.self_test:self_test()
 elif a.output and a.steps==STEPS:run(a.output)
 else:raise SystemExit('Expected --output and --steps 5')
