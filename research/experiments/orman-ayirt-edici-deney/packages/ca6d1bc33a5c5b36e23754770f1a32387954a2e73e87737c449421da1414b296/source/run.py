import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import argparse,itertools,time,json
import numpy as np
from run_helpers import emit,save
SEEDS=list(range(57001,57065)); SCENARIOS=['known-clean','known-noisy','outside-hidden','outside-visible']; ARMS=['family-active','table-active','mix-passive','mix-entropy','mix-eig','mix-eig-limited','mix-eig-known-noise']; CHECKS=[0,4,8,16,24]; TOTAL=len(SEEDS)*len(SCENARIOS); STEPS=len(ARMS)
RULES=np.array([[0,0,0,0],[3,3,3,3],[1,2,3,3],[0,0,1,2],[3,2,1,0],[0,1,2,3]])
MAPS=np.array(list(itertools.product(range(4),repeat=4))); FAMILY=np.array([any(np.array_equal(m,r) for r in RULES) for m in MAPS]); NOISE=np.array([0.,.10,.20,.35]); COST=np.array([1,1,1,3]); N=6
# uniform replacement, with tiny numerical floor for misspecification; rows m, noise, state, response
LIK=(1-NOISE[None,:,None,None])*(MAPS[:,None,:,None]==np.arange(4)[None,None,None,:])+NOISE[None,:,None,None]/4
LIK=np.maximum(LIK,1e-12); LIK/=LIK.sum(-1,keepdims=True)
def entropy(p,axis=-1):return -np.sum(p*np.log(np.maximum(p,1e-300)),axis=axis)
COND=entropy(LIK)
def norm(x):return x/x.sum()
def prior(arm,noise):
 if arm=='family-active': a=FAMILY.astype(float)/FAMILY.sum()
 elif arm=='table-active': a=np.full(len(MAPS),1/len(MAPS))
 else: a=np.where(FAMILY,.5/FAMILY.sum(),.5/(len(MAPS)-FAMILY.sum()))
 b=np.ones(len(NOISE))/len(NOISE)
 if arm=='mix-eig-known-noise':b=(NOISE==noise).astype(float)
 return a[:,None]*b[None,:]
def predict(p):
 m=p.sum(1); return np.array([np.bincount(MAPS[:,s],weights=m,minlength=4) for s in range(4)])
def choice(p,arm,affordable,rng):
 if arm=='mix-passive':return int(rng.choice(affordable))
 pred=np.einsum('mn,mnsy->sy',p,LIK); h=entropy(pred)
 if arm=='mix-entropy': score=h/COST
 else:
  # Information about the map, marginalizing noise conditional on each map;
  # information about nuisance noise alone is not rewarded.
  mass=p.sum(1); conditional=np.einsum('mn,mnsy->msy',p,LIK)/np.maximum(mass[:,None,None],1e-300)
  score=(h-np.einsum('m,ms->s',mass,entropy(conditional)))/COST
 best=max(score[s] for s in affordable); return int(rng.choice([s for s in affordable if abs(score[s]-best)<1e-10]))
def metric(pred,truth,probs,seen,chain):
 ok=pred==truth; un=seen==0; conf=probs.max(2); sel=conf>=.9
 a,b,s=chain.T; cp=pred[b,pred[a,s]];ct=truth[b,truth[a,s]]
 return dict(correct=int(ok.sum()),total=int(ok.size),map_correct=int(ok.all(1).sum()),map_total=N,hidden_correct=int(ok[:,3].sum()),hidden_total=N,unseen_correct=int((ok&un).sum()),unseen_total=int(un.sum()),selected_correct=int((ok&sel).sum()),selected_total=int(sel.sum()),chain_correct=int((cp==ct).sum()),chain_total=len(ct),predictions=pred.tolist(),probabilities=probs.tolist(),seen=seen.tolist(),chain_predictions=cp.tolist(),chain_truth=ct.tolist(),brier=float(np.mean(np.sum((probs-np.eye(4)[truth])**2,axis=2))))
def make(seed,scenario):
 rng=np.random.default_rng(seed); truth=RULES[rng.permutation(N)].copy(); noise={'known-clean':0.,'known-noisy':.20,'outside-hidden':.20,'outside-visible':.20}[scenario]
 if scenario=='outside-hidden':
  # Same low states as known family; only state 3 differs. Choose two different maps.
  ids=rng.choice(N,2,replace=False)
  for i in ids: truth[i,3]=(truth[i,3]+int(rng.integers(1,4)))%4
 elif scenario=='outside-visible':
  ids=rng.choice(N,2,replace=False)
  for i in ids:
   while True:
    m=rng.integers(0,4,4)
    if not any(np.array_equal(m,r) for r in RULES) and not any(np.array_equal(m[:3],r[:3]) for r in RULES):break
   truth[i]=m
 else:ids=[]
 if scenario.startswith('outside'):
  # ensure replacements not accidentally another supplied map
  for i in ids: assert not any(np.array_equal(truth[i],r) for r in RULES)
 # Shared potential answers by alias/state/repetition, independent of choice policy.
 obs=np.broadcast_to(truth[:,:,None],(N,4,24)).copy(); mask=rng.random(obs.shape)<noise; obs[mask]=rng.integers(0,4,int(mask.sum()))
 chain=np.column_stack((rng.integers(0,N,96),rng.integers(0,N,96),rng.integers(0,4,96)))
 return truth,noise,obs,chain

def world(seed,scenario,index,live=True):
 truth,noise,obs,chain=make(seed,scenario); r=dict(seed=seed,scenario=scenario,status='complete',truth=truth.tolist(),noise=noise,observations=obs.tolist(),chains=chain.tolist(),policies={})
 for step,arm in enumerate(ARMS,1):
  ps=[prior(arm,noise) for _ in range(N)]; seen=np.zeros((N,4),int); spent=np.zeros(N,int); queries=[]; rows=[]; rng=np.random.default_rng(seed+900000)
  for budget in CHECKS:
   for alias,p in enumerate(ps):
    while spent[alias]<budget:
     candidates=[s for s in range(3 if arm.endswith('limited') else 4) if COST[s]<=budget-spent[alias]]
     s=choice(p,arm,candidates,rng); rep=int(seen[alias,s]); y=int(obs[alias,s,rep]); p=norm(p*LIK[:,:,s,y]);seen[alias,s]+=1;spent[alias]+=COST[s];queries.append(dict(alias=alias,state=s,repeat=rep,response=y,cost=int(COST[s]),spent=int(spent[alias])))
    ps[alias]=p
   probs=np.array([predict(p) for p in ps]);m=metric(probs.argmax(2),truth,probs,seen,chain);rows.append(dict(budget=budget,metrics=m,queries=len(queries),family_mass=[float(p[FAMILY].sum()) for p in ps],noise_posterior=[p.sum(0).tolist() for p in ps]))
  r['policies'][arm]=dict(rows=rows,queries=queries)
  if live:emit('LAB_PROGRESS',dict(step=step,steps=STEPS))
 m=r['policies']['mix-eig']['rows'][-1]['metrics'];r['tests']=dict(final=dict(groups=dict(all=dict(exact=m['correct'],total=m['total']))))
 if live:emit('LAB_LIVE',dict(run=index,step=STEPS,phase='final',metrics={'maps':dict(correct=m['map_correct'],total=m['map_total']),'hidden':dict(correct=m['hidden_correct'],total=m['hidden_total']),'chain':dict(correct=m['chain_correct'],total=m['chain_total']),'confidence':dict(correct=m['selected_correct'],total=m['selected_total'])}))
 return r

def validate(r):
 truth=np.array(r['truth']); obs=np.array(r['observations']); chain=np.array(r['chains']); assert set(r['policies'])==set(ARMS)
 for arm,p in r['policies'].items():
  seen=np.zeros((N,4),int);spent=np.zeros(N,int);i=0
  for row in p['rows']:
   for q in p['queries'][i:row['queries']]:
    a,s,j,y,c=q['alias'],q['state'],q['repeat'],q['response'],q['cost'];assert j==seen[a,s] and y==obs[a,s,j] and c==COST[s];assert arm!='mix-eig-limited' or s<3;seen[a,s]+=1;spent[a]+=c;assert spent[a]==q['spent']
   i=row['queries'];assert np.all(spent==row['budget']);m=row['metrics'];probs=np.array(m['probabilities']);assert np.allclose(probs.sum(2),1);assert np.all(probs>=0);assert m==metric(probs.argmax(2),truth,probs,seen,chain)
  assert i==len(p['queries'])
 json.dumps(r,allow_nan=False)
LIMITS=['Artificial four-state device world. Six aliases, explicit role and state indices, known device invariance, given sequential composition; no Turkish language understanding or role discovery claim. Full map hypothesis space (256 functions) is supplied, not autonomously invented. Two outside-family functions replace known ones; hidden exceptions match a supplied function on initial states 0–2.','All arms share potential responses by alias, initial state and repetition. State 3 costs 3, other states cost 1; equal cost per alias, unequal query count and compute. Limited arm cannot query state 3; budget checkpoints constrain affordable choices. Noise model is specified (uniform replacement); unknown-noise arms infer one of four supplied levels independently per alias, known-noise oracle knows true level. No source correlation model.','Active selector computes mutual information about mapping, marginalizing noise; entropy arm uses predictive entropy; both divide by cost. Prior mixture has 50% known-family mass and 50% other maps; table arm uniform all maps. Conditional information about map excludes nuisance noise. Inference not neural.','Primary comparisons: mix-eig vs mix-eig-limited on state 3 exact output at budget 16 in outside-hidden; mix-eig vs family-active on full-map exact at budget 24 in outside scenarios; mix-eig vs mix-passive on full-map exact at budget 8 across scenarios. Seed-cluster paired bootstrap, no test feedback or tuning, no independent natural corpus. Full-map evaluation includes observed entries; unobserved entries reported separately. Composition evaluated on new random sequences, supplied execute-order semantics, not learned.']
def run(path,seeds=SEEDS,scenarios=SCENARIOS):
 t=time.monotonic();total=len(seeds)*len(scenarios);r=dict(version='ayirt-edici-deney-1',experiment='Ayırt Edici Deney',state='running',config=dict(seeds=seeds,scenarios=scenarios,arms=ARMS,checkpoints=CHECKS,costs=COST.tolist(),rules=RULES.tolist(),noise_candidates=NOISE.tolist(),limitations=LIMITS),runs=[])
 try:
  for i,(seed,scenario) in enumerate(itertools.product(seeds,scenarios),1):
   emit('LAB_RUN',dict(index=i,total=total,arm=scenario,seed=seed));w=world(seed,scenario,i);validate(w);r['runs'].append(w)
   if i==1 or i%8==0:save(path,r)
  r['state']='complete'
 except KeyboardInterrupt:r['state']='stopped';raise
 except Exception as e:r['state']='error';r['error']=repr(e);raise
 finally:r['elapsed_seconds']=time.monotonic()-t;save(path,r)
def self_test():
 for seed in [101,102,103]:
  for s in SCENARIOS:validate(world(seed,s,1,False))
 print('Smoke: 12 worlds, 84 policies, 420 checkpoints; cost, response sharing, metrics, probability normalization verified.')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--output');p.add_argument('--self-test',action='store_true');a=p.parse_args()
 if a.self_test:self_test()
 elif a.output and a.steps==STEPS:run(a.output)
 else:raise SystemExit('Expected --output and --steps 7')
