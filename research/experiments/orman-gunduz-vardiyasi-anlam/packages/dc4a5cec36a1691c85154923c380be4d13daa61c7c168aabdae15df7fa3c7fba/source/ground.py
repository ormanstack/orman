import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,json,time,itertools
import numpy as np
from run_helpers import emit,save
SEEDS=list(range(55001,55033)); WORLDS=['clean','noisy','outside-family']; ARMS=['table-passive','rules-passive','table-active','rules-active','hybrid-active']; CHECKS=[0,1,2,4,8]; STEPS=len(ARMS); TOTAL=len(SEEDS)*len(WORLDS)
WORDS=['zef','nup','miv','töş','ral','pük']; DEVICES=['avize','kitaplık','akvaryum']; RULES=np.array([[0,0,0,0],[3,3,3,3],[1,2,3,3],[0,0,1,2],[3,2,1,0],[0,1,2,3]])
NAMES=['söndür','tam aydınlat','bir kademe artır','bir kademe azalt','tersine çevir','değiştirme']; OUTSIDE=np.array([[2,0,3,1],[1,2,3,0]])
LIMITS=['Controlled Turkish command shell with explicit device/verb slots and numerical state observations. Nonce verbs are randomly assigned each seed; no natural-language parsing, segmentation, or natural lexical meaning claim.','Six supplied deterministic operator hypotheses; table arm independently learns the four possible values for each input. Noise rate is supplied to all learners. No training observation at brightness 3, nor on held-out device akvaryum. Device-invariance is a shared assumption, not discovered.','Outside-family worlds include an operator distinguishable at observed inputs and one exactly indistinguishable from a supplied operator on inputs 0–2. No method can identify the latter from those observations alone.','Primary paired comparison: rules-active vs rules-passive at 2 observations per alias in clean/noisy worlds, held-out initial brightness 3. Secondary: hybrid vs rules in outside-family; exact map, selective risk, state coverage. Seed clusters shared across scenarios; no independent natural corpus. All methods equal observation counts; compute and prior complexity differ.']
def norm(p):return p/p.sum()
def entropy(p):return -np.sum(p*np.log(np.maximum(p,1e-300)),axis=-1)
def channel(noise):return (1-noise)*np.eye(4)+noise*(1-np.eye(4))/3
class Learner:
 def __init__(self,noise,kind):
  self.ch=channel(noise);self.ch=np.maximum(self.ch,1e-12);self.ch/=self.ch.sum(1,keepdims=True)
  self.kind=kind;self.r=np.full(6,1/6);self.t=np.full((4,4),.25);self.logratio=0.
 def weight(self):return float(1/(1+np.exp(-np.clip(self.logratio,-700,700))))
 def probs(self):
  p=np.array([np.bincount(RULES[:,s],weights=self.r,minlength=4) for s in range(4)])
  if self.kind=='rules':return p
  if self.kind=='table':return self.t.copy()
  w=self.weight();return w*p+(1-w)*self.t
 def update(self,s,y):
  a=self.r*self.ch[RULES[:,s],y];b=self.t[s]*self.ch[:,y];self.logratio+=np.log(a.sum())-np.log(b.sum());self.r=norm(a);self.t[s]=norm(b)
 def pick(self,rng):
  scores=entropy(self.probs()[:3]@self.ch);best=np.flatnonzero(np.isclose(scores,scores.max(),atol=1e-10,rtol=0));return int(rng.choice(best))
def summarize(pred,truth,prob,seen):
 pred=np.asarray(pred);truth=np.asarray(truth);prob=np.asarray(prob);ok=pred==truth;conf=prob.max(2);selected=conf>=.8;notseen=~np.asarray(seen,dtype=bool)
 return dict(correct=int(ok[:,3].sum()),total=len(truth),all_correct=int(ok.sum()),all_total=ok.size,rule_correct=int(ok.all(1).sum()),rule_total=len(truth),unseen_correct=int((ok&notseen).sum()),unseen_total=int(notseen.sum()),selected_correct=int((ok&selected).sum()),selected_total=int(selected.sum()),brier=float(np.mean(np.sum((prob-np.eye(4)[truth])**2,axis=2))),predictions=pred.tolist(),probabilities=prob.tolist(),seen=np.asarray(seen,dtype=int).tolist())
def world(seed,scenario,index,live=True):
 rng=np.random.default_rng(seed);perm=rng.permutation(6);truth=RULES[perm].copy();noise=0 if scenario=='clean' else (.15 if scenario=='noisy' else .10)
 if scenario=='outside-family':
  # fixed position relative to shuffled hypothesis assignments, not exposed to learner
  truth[np.flatnonzero(perm==0)[0]]=OUTSIDE[0];truth[np.flatnonzero(perm==2)[0]]=OUTSIDE[1]
 passive=rng.integers(0,3,(6,8));dev=rng.integers(0,2,(6,8));u=rng.random((6,8,3));wrong=rng.integers(0,3,(6,8,3));ties=rng.integers(0,2**32,(6,8),dtype=np.uint64)
 r=dict(seed=seed,scenario=scenario,status='complete',truth=truth.tolist(),noise=noise,words=WORDS,policies={})
 for step,arm in enumerate(ARMS,1):
  kind=arm.split('-')[0];ls=[Learner(noise,kind) for _ in WORDS];seen=np.zeros((6,4),dtype=bool);queries=[];rows=[]
  for n in range(9):
   if n in CHECKS:
    probs=np.array([l.probs() for l in ls]);m=summarize(probs.argmax(2),truth,probs,seen);rows.append(dict(budget=n,observations=n*6,metrics=m,rule_family_probability=[l.weight() for l in ls]))
   if n==8:break
   for j,l in enumerate(ls):
    s=int(passive[j,n]) if arm.endswith('passive') else l.pick(np.random.default_rng(int(ties[j,n])))
    actual=int(truth[j,s]);alt=[k for k in range(4) if k!=actual];y=int(alt[wrong[j,n,s]]) if u[j,n,s]<noise else actual
    before=[0]*3;d=int(dev[j,n]);before[d]=s;after=before.copy();after[d]=y
    queries.append(dict(alias=j,round=n+1,device=d,command=f'{DEVICES[d]} cihazını {WORDS[j]}.',before=before,after=after));l.update(s,y);seen[j,s]=True
  r['policies'][arm]=dict(rows=rows,queries=queries)
  if live:emit('LAB_PROGRESS',dict(step=step,steps=STEPS))
 m=r['policies']['hybrid-active']['rows'][-1]['metrics'];r['tests']=dict(final=dict(groups=dict(all=dict(exact=m['correct'],total=m['total']))))
 if live:emit('LAB_LIVE',dict(run=index,step=STEPS,phase='final',metrics={'transfer':dict(correct=m['correct'],total=m['total']),'rules':dict(correct=m['rule_correct'],total=m['rule_total']),'observed':dict(correct=m['all_correct'],total=m['all_total']),'passive':dict(correct=r['policies']['rules-passive']['rows'][-1]['metrics']['correct'],total=m['total'])}))
 return r
def validate(r):
 truth=np.array(r['truth']);assert len(r['policies'])==5
 for arm,p in r['policies'].items():
  assert [x['budget'] for x in p['rows']]==CHECKS and len(p['queries'])==48
  for row in p['rows']:
   seen=np.zeros((6,4),bool)
   for q in p['queries'][:row['observations']]:
    d=q['device'];s=q['before'][d];assert d<2 and s<3;seen[q['alias'],s]=True
   m=row['metrics'];prob=np.array(m['probabilities']);assert np.allclose(prob.sum(2),1) and np.all(prob>=0);assert m==summarize(prob.argmax(2),truth,prob,seen)
 assert r['policies']['table-passive']['queries']==r['policies']['rules-passive']['queries'];json.dumps(r,allow_nan=False)
def run(path):
 t=time.monotonic();r=dict(version='anlamin-dayanagi-1',experiment='Anlamın Dayanağı',state='running',config=dict(seeds=SEEDS,worlds=WORLDS,arms=ARMS,checkpoints=CHECKS,rules=RULES.tolist(),rule_names=NAMES,limitations=LIMITS,heldout_initial_state=3,heldout_device=DEVICES[2]),runs=[])
 try:
  for i,(seed,scenario) in enumerate(itertools.product(SEEDS,WORLDS),1):
   emit('LAB_RUN',dict(index=i,total=TOTAL,arm='Durum gözlemi',seed=seed));w=world(seed,scenario,i);validate(w);r['runs'].append(w);save(path,r)
  r['state']='complete'
 except KeyboardInterrupt:r['state']='stopped';raise
 except Exception as e:r['state']='error';r['error']=repr(e);raise
 finally:r['elapsed_seconds']=time.monotonic()-t;save(path,r)
def self_test():
 assert np.array_equal(OUTSIDE[1,:3],RULES[2,:3]) and OUTSIDE[1,3]!=RULES[2,3]
 for seed in [101,102]:
  for scenario in WORLDS:validate(world(seed,scenario,1,False))
 print('Smoke: 6 worlds, 30 policies, 150 checkpoints; matched observations, hidden-state/device holdout, probability normalization and metrics verified')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--output');p.add_argument('--self-test',action='store_true');a=p.parse_args()
 if a.self_test:self_test()
 elif a.output and a.steps==STEPS:run(a.output)
 else:raise SystemExit('Expected --output and --steps 5')
