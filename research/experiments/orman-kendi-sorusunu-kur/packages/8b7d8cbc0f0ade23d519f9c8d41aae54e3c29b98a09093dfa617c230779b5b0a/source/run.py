"""Constructive membership queries in a finite Boolean grammar; no natural-language claims."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
import argparse,itertools,time,json
import numpy as np
from run_helpers import emit,save
D=10; SEEDS=list(range(36001,36021)); FAMILIES=['xor2','and2','and3','and4']; RATES=[.01,.10]; POLICIES=['random','pool_eig','construct_eig','pool_expand','construct_expand','construct_full']; BUDGETS=[8,16,32,64]; STEPS=len(POLICIES); TOTAL=len(SEEDS)*len(FAMILIES)*len(RATES); C=16
X=((np.arange(2**D)[:,None]>>np.arange(D))&1).astype(np.int8); TRAIN=np.flatnonzero(X.sum(1)%2==0); TEST=np.flatnonzero(X.sum(1)%2==1)
RULES=[]
for k in (1,2,3,4):
 for ids in itertools.combinations(range(D),k):
  for bs in itertools.product([0,1],repeat=k):
   RULES.append(('and'+str(k),ids,bs))
  if k==2:
   for b in (0,1):RULES.append(('xor2',ids,(b,)))
# Only and1/2, xor2 initially; expansion adds and3. and4 never accessible.
BASE=[r for r in RULES if r[0] in ('and1','and2','xor2')]; EXT=BASE+[r for r in RULES if r[0]=='and3']; NB=len(BASE); H=len(EXT)
def eval_rule(r,x):
 typ,ids,bs=r; y=x[...,list(ids)]
 return (y[...,0]^y[...,1]^bs[0]) if typ=='xor2' else np.all(y==bs,axis=-1).astype(np.int8)
P=np.array([eval_rule(r,X) for r in EXT],dtype=np.int8)
# Oracle exposed to policy only as query function; evaluation remains separate, same process.
class Oracle:
 def __init__(self,rule,rate,seed):
  self.truth=eval_rule(rule,X); self.rate=rate; self.seed=seed
 def ask(self,q,n):
  assert int(q) in TRAIN_SET
  return int(self.truth[q] ^ (np.random.default_rng(np.random.SeedSequence([self.seed,int(q),int(n)])).random()<self.rate))
TRAIN_SET=set(TRAIN.tolist())
def entropy(p):
 p=np.clip(p,1e-12,1-1e-12);return -p*np.log2(p)-(1-p)*np.log2(1-p)
def weights(logw):
 w=np.exp(logw-logw.max());return w/w.sum()
def draw_query(a,b,rng):
 # Synthesize a satisfying assignment of a disagreement constraint, not search a prewritten question list.
 ids=sorted(set(a[1])|set(b[1])); loc=np.array(list(itertools.product([0,1],repeat=len(ids))),dtype=np.int8)
 full=np.zeros((len(loc),D),dtype=np.int8);full[:,ids]=loc
 good=np.flatnonzero(eval_rule(a,full)!=eval_rule(b,full))
 if not len(good):return int(rng.choice(TRAIN))
 q=rng.integers(0,2,D,dtype=np.int8);q[ids]=loc[rng.choice(good)]; free=list(set(range(D))-set(ids));assert free
 if q.sum()%2:q[free[int(rng.integers(len(free)))]]^=1
 result=int(q@ (1<<np.arange(D)));assert result in TRAIN_SET;return result

def candidates(w,rng,construct):
 if not construct:return rng.choice(TRAIN,C,replace=False)
 a=rng.choice(len(w),C,p=w); b=rng.choice(len(w),C,p=w)
 return np.array([draw_query(EXT[i],EXT[j],rng) for i,j in zip(a,b)],dtype=int)

def episode(ask,rate,seed,policy,truth_test,budget=64):
 rng=np.random.default_rng(seed); active=H if policy=='construct_full' else NB; expanded_at=0 if active==H else None; history=[]; counts={}; checkpoints=[]; surprise=[]; logw=np.zeros(active); informative=0; evals=0
 for t in range(budget):
  w=weights(logw); qs=candidates(w,rng,policy.startswith('construct')); probs=w@P[:active,qs];evals+=len(qs)
  if policy=='random':j=int(rng.integers(len(qs)))
  else:
   scores=entropy(rate+(1-2*rate)*probs)-entropy(rate); best=np.flatnonzero(np.isclose(scores,scores.max(),atol=1e-12,rtol=0));j=int(rng.choice(best))
  q=int(qs[j]); a=ask(q,counts.get(q,0));counts[q]=counts.get(q,0)+1;history.append([q,a]);informative+=int(.1<probs[j]<.9)
  pa=rate+(1-2*rate)*(probs[j] if a else 1-probs[j]);surprise.append(float(pa)); logw+=np.log(np.where(P[:active,q]==a,1-rate,rate))
  # Frozen trigger: >=2 highly surprising responses within last 8; compare against no expansion and always full.
  if policy.endswith('expand') and active==NB and sum(v<.20 for v in surprise[-8:])>=2:
   active=H;expanded_at=t+1;logw=np.zeros(H)
   for k,v in history:logw+=np.log(np.where(P[:,k]==v,1-rate,rate))
  if t+1 in BUDGETS or t+1==budget:
   w=weights(logw);p=w@P[:active,TEST];pred=p>=.5;true=truth_test.astype(bool);map_pred=P[int(w.argmax()),TEST].astype(bool);pos=int(true.sum());neg=len(true)-pos
   checkpoints.append(dict(budget=t+1,correct=int((pred==true).sum()),total=len(true),positive_correct=int((pred&true).sum()),positive_total=pos,negative_correct=int((~pred&~true).sum()),negative_total=neg,exact_map=int(np.array_equal(map_pred,true)),brier=float(np.mean((p-true)**2)),unique_queries=len(counts),informative_queries=informative,candidate_evaluations=evals,expanded_at=expanded_at,posterior_max=float(w.max()),predictions=pred.astype(int).tolist()))
 return dict(checkpoints=checkpoints,queries=history,surprise=surprise)

def one(seed,family,rate,index,live=True,budget=64):
 world_seed=seed+10000*FAMILIES.index(family)+100000*RATES.index(rate);rng=np.random.default_rng(world_seed); group=[r for r in RULES if r[0]==family];rule=group[int(rng.integers(len(group)))]; oracle=Oracle(rule,rate,world_seed);truth=oracle.truth[TEST];out=dict(seed=seed,family=family,rate=rate,status='complete',target_rule=rule,truth=truth.tolist(),policies={})
 for step,pol in enumerate(POLICIES,1):
  res=episode(oracle.ask,rate,world_seed+500000,pol,truth,budget);out['policies'][pol]=res;m=res['checkpoints'][-1]
  if live:
   emit('LAB_PROGRESS',{'step':step,'steps':STEPS});emit('LAB_ELI5',{'text':f'{pol}: rakip kuralları ayıracak sorular arıyoruz.'});emit('LAB_LIVE',{'run':index,'step':step,'phase':pol,'metrics':{'accuracy':{'correct':m['correct'],'total':m['total']},'positive':{'correct':m['positive_correct'],'total':m['positive_total']},'unique':{'correct':m['unique_queries'],'total':budget},'informative':{'correct':m['informative_queries'],'total':budget}}})
 m=out['policies']['construct_expand']['checkpoints'][-1];out['tests']={'final':{'groups':{'all':{'correct':m['correct'],'total':m['total']}}}};return out

def run(output):
 start=time.monotonic();o=dict(version='kendi-sorusunu-kur-1',experiment='Kendi Sorusunu Kur — Rakip Kurallar',state='running',config=dict(seeds=SEEDS,families=FAMILIES,rates=RATES,policies=POLICIES,budgets=BUDGETS,base_hypotheses=NB,expanded_hypotheses=H,candidate_budget=C,limitations=['Boolean feature schema and rule grammar supplied; constructed query is not free-form language or invented predicate.','and4 deliberately outside both hypothesis libraries.','Known independent witness error rate; expansion trigger fixed but uncalibrated.','Equal oracle queries and candidate scoring count, not equal compute or memory; construction may duplicate candidates.','Disjoint even-parity query / odd-parity test inputs. All test labels evaluator-only; same process, not security isolation.','Fresh synthetic seeds, exploratory protocol; no final tuning.']),runs=[])
 try:
  for seed in SEEDS:
   for fam in FAMILIES:
    for rate in RATES:
     i=len(o['runs'])+1;emit('LAB_RUN',{'index':i,'total':TOTAL,'arm':f'{fam} / %{rate*100:.0f}','seed':seed});o['runs'].append(one(seed,fam,rate,i));save(output,o)
  o['state']='complete'
 except KeyboardInterrupt:o['state']='stopped';raise
 except Exception as e:o['state']='error';o['error']=repr(e);raise
 finally:o['elapsed_seconds']=time.monotonic()-start;save(output,o)

def self_test():
 assert not TRAIN_SET.intersection(TEST.tolist());assert len(np.unique(P,axis=0))==H;assert all(r[0]!='and4' for r in EXT)
 rng=np.random.default_rng(1)
 for _ in range(30):
  i,j=rng.choice(H,2,replace=False);q=draw_query(EXT[i],EXT[j],rng);assert P[i,q]!=P[j,q]
 for fam in ('xor2','and3','and4'):
  z=one(1,fam,.01,1,False,8)
  for v in z['policies'].values():
   m=v['checkpoints'][-1];assert len(v['queries'])==8;assert m['correct']==sum(a==b for a,b in zip(m['predictions'],z['truth']));assert m['candidate_evaluations']==8*C
  json.dumps(z,allow_nan=False)
 print('Self-test passed: disjoint split, unique hypotheses, constructive disagreement, reduced six-policy runs, accounting.')
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('mode',nargs='?',default='fresh');a.add_argument('--steps',type=int,default=STEPS);a.add_argument('--output');a.add_argument('--self-test',action='store_true');x=a.parse_args()
 if x.self_test:self_test()
 elif x.output and x.steps==STEPS:run(x.output)
 else:raise SystemExit(f'Expected --steps {STEPS} and --output')
