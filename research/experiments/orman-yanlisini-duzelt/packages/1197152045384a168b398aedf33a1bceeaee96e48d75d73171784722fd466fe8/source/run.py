import argparse,itertools,json,time
import numpy as np
from run_helpers import emit,save
SEEDS=list(range(37001,37025)); WORLDS=['stable','context','time','local','source']; RATES=[.05,.20]; POLICIES=['frozen','recent','stable','context','time','source','adaptive','known_structure']; STEPS=len(POLICIES); TOTAL=len(SEEDS)*len(WORLDS)*len(RATES)
BLOCKS=6; PER=16; CHECKS=[2,4,6]; D=8
X=np.array(list(itertools.product([0,1],repeat=D)),dtype=np.int8); TRAIN=np.flatnonzero(X.sum(1)%2==0); TEST=np.flatnonzero(X.sum(1)%2==1)
P=np.array([X[:,i]^b for i in range(D) for b in (0,1)]+[X[:,i]^X[:,(i+1)%D] for i in range(D)],dtype=np.int8); K=len(P)
# model assigns a rule to each of 2 groups; candidate switch dates are not actual truth metadata.
STRUCT=[('stable',-1,-1),('context',-1,-1),('source',-1,-1)]+[(f,t,c) for f in ['time','local'] for t in [2,3,4] for c in ([-1] if f=='time' else [0,1])]
TYPES=['stable','context','source','time','local']
def group(s,t,c,source):
 f,when,which=s
 if f=='stable':return 0
 if f=='context':return c
 if f=='source':return source
 if f=='time':return int(t>=when)
 return int(t>=when and c==which)
def logsum(a):
 m=np.max(a);return float(m+np.log(np.exp(a-m).sum()))
def infer(obs,rate,indices):
 # Uniform rule prior independently for each group; integrate rather than maximize likelihood.
 logs=[]; posts=[]
 for i in indices:
  s=STRUCT[i]; ll=np.zeros((2,K));
  for t,c,src,x,y in obs:ll[group(s,t,c,src)]+=np.where(P[:,x]==y,np.log1p(-rate),np.log(rate))
  norm=np.array([logsum(row) for row in ll]); posts.append(np.exp(ll-norm[:,None]));
  # Equal mass for each permitted family, distributed across its switch dates / sides.
  n=sum(STRUCT[j][0]==s[0] for j in indices);logs.append(float(sum(norm)-2*np.log(K)-np.log(n)))
 logs=np.array(logs);w=np.exp(logs-logsum(logs));return w,posts

def predict(indices,w,posts,t,c):
 # Source zero is reference target, specified as part of task, never actual test label.
 return sum(w[j]*(posts[j][group(STRUCT[i],t,c,0)]@P[:,TEST]) for j,i in enumerate(indices))
def world(seed,f,rate):
 rng=np.random.default_rng(np.random.SeedSequence([seed,WORLDS.index(f),RATES.index(rate)])); a,b=rng.choice(K,2,replace=False); t0=int(rng.choice([2,3,4])); side=int(rng.integers(2)); s=(f,t0 if f in ('time','local') else -1,side if f=='local' else -1); si=STRUCT.index(s); obs=[]
 for t in range(BLOCKS):
  for c in (0,1):
   # Both sources observed at each time/context; early legacy bias common to all worlds.
   sources=[0]+[1]+rng.binomial(1,.75 if t<2 else .25,PER//2-2).tolist();rng.shuffle(sources)
   for src in sources:
    x=int(rng.choice(TRAIN)); y=int(P[[a,b][group(s,t,c,src)],x])^int(rng.random()<rate);obs.append([t,c,int(src),x,y])
 # Reference target is generated only for evaluator; at source world source=1 has systematic different rule.
 truth=np.array([[P[[a,b][group(s,t,c,0)],TEST] for c in (0,1)] for t in range(BLOCKS)],dtype=np.int8)
 return obs,truth,si,[int(a),int(b)]
def method(obs,rate,policy,si,truth):
 out=[]
 for n in CHECKS:
  data=[o for o in obs if o[0]<n]; indices=[0]
  if policy=='frozen':data=[o for o in data if o[0]<2]
  elif policy=='recent':data=[o for o in data if o[0]==n-1]
  elif policy in ('context','time','source'):indices=[i for i,s in enumerate(STRUCT) if s[0] in ('stable',policy)]
  elif policy=='adaptive':indices=list(range(len(STRUCT)))
  elif policy=='known_structure':indices=[si]
  w,posts=infer(data,rate,indices); probs=np.array([[predict(indices,w,posts,t,c) for c in (0,1)] for t in range(n)]);pred=probs>=.5; true=truth[:n].astype(bool); hit=pred==true; family={f:float(sum(w[j] for j,i in enumerate(indices) if STRUCT[i][0]==f)) for f in TYPES}; chosen=max(family,key=family.get)
  out.append(dict(block=n,observations=len(data),current_correct=int(hit[-1].sum()),current_total=int(hit[-1].size),past_correct=int(hit[:2].sum()),past_total=int(hit[:2].size),context0_correct=int(hit[-1,0].sum()),context0_total=int(hit[-1,0].size),structure_correct=int(chosen==STRUCT[si][0]),chosen=chosen,structure_posterior=family,structure_weights=[ [list(STRUCT[i]),float(w[j])] for j,i in enumerate(indices)],brier=float(np.mean((probs-true)**2)),predictions=pred.astype(np.int8).tolist()))
 return out

def one(seed,f,rate,index,live=True):
 obs,truth,si,rules=world(seed,f,rate); out=dict(seed=seed,family=f,rate=rate,status='complete',truth=truth.tolist(),observations=obs,target_structure=list(STRUCT[si]),target_rules=rules,policies={})
 for step,pol in enumerate(POLICIES,1):
  res=method(obs,rate,pol,si,truth);out['policies'][pol]=res;m=res[-1]
  if live:
   emit('LAB_PROGRESS',dict(step=step,steps=STEPS));emit('LAB_ELI5',dict(text=f'{pol}: Eski bilgi, yeni kanıt ve bağlam karşılaştırılıyor.'));emit('LAB_LIVE',dict(run=index,step=step,phase=pol,metrics={k:dict(correct=m[a],total=m[b]) for k,a,b in [('current','current_correct','current_total'),('past','past_correct','past_total'),('context','context0_correct','context0_total')] }|{'structure':dict(correct=m['structure_correct'],total=1)}))
 m=out['policies']['adaptive'][-1];out['tests']=dict(final=dict(groups=dict(all=dict(correct=m['current_correct'],total=m['current_total']))));return out

def run(output):
 start=time.monotonic();o=dict(version='yanlisini-duzelt-1',experiment='Yanlışını Düzelt — Bilgi Ne Zaman Değişir?',state='running',config=dict(seeds=SEEDS,worlds=WORLDS,rates=RATES,policies=POLICIES,blocks=BLOCKS,observations_per_block=PER,checkpoints=CHECKS,rules=K,structures=STRUCT,limitations=['Synthetic Boolean rules; fixed candidate rule and structural families, known independent random error rate.','Source zero designated reference by task; source one may systematically differ. Source identity and time/context observed; true rules and switch time withheld except known_structure comparator.','All policies see identical evidence stream; frozen/recent discard evidence by design; computation and memory not matched.','Odd-parity test inputs disjoint from even-parity observations; evaluator in same process, not security isolation.','Exploratory fresh seeds; no natural language or open-ended rule discovery. Historical accuracy evaluated using true past state, not current rule retroactively.']),runs=[])
 try:
  for seed in SEEDS:
   for f in WORLDS:
    for rate in RATES:
     i=len(o['runs'])+1;emit('LAB_RUN',dict(index=i,total=TOTAL,arm=f'{f} / %{rate*100:.0f}',seed=seed));o['runs'].append(one(seed,f,rate,i));save(output,o)
  o['state']='complete'
 except KeyboardInterrupt:o['state']='stopped';raise
 except Exception as e:o['state']='error';o['error']=repr(e);raise
 finally:o['elapsed_seconds']=time.monotonic()-start;save(output,o)
def self_test():
 assert not set(TRAIN)&set(TEST);assert len(np.unique(P,axis=0))==K
 for f in WORLDS:
  z=one(123,f,.05,1,False);truth=np.array(z['truth']);assert len(z['observations'])==96
  for pol,cs in z['policies'].items():
   for m in cs:
    n=m['block'];hit=np.array(m['predictions'])==truth[:n];assert int(hit[-1].sum())==m['current_correct'];assert int(hit[:2].sum())==m['past_correct'];assert abs(sum(m['structure_posterior'].values())-1)<1e-9
  assert z['policies']['known_structure'][-1]['structure_correct']==1;json.dumps(z,allow_nan=False)
  # Every block/context sees both sources. Reference truth unaffected by source bias.
  for t,c in itertools.product(range(BLOCKS),range(2)):assert {o[2] for o in z['observations'] if o[:2]==[t,c]}=={0,1}
 print('Self-test passed: five worlds, all policies, count checks, source crossing, disjoint inputs, JSON.')
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('mode',nargs='?',default='fresh');a.add_argument('--steps',type=int,default=STEPS);a.add_argument('--output');a.add_argument('--self-test',action='store_true');x=a.parse_args()
 if x.self_test:self_test()
 elif x.output and x.steps==STEPS:run(x.output)
 else:raise SystemExit(f'Expected --steps {STEPS} and --output')
