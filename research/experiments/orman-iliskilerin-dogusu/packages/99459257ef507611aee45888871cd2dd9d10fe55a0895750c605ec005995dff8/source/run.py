"""Discover short reusable action programs from anonymous transition traces."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,itertools,json,time,tempfile
import numpy as np
from run_helpers import emit,save
S=8; A=8; G=4; N=16; T=6; STEPS=3
SEEDS=list(range(140000,140128)); SCENARIOS=['clean','sparse','noise','ambiguous','side-effects','conditional','exceptions','novel']; TOTAL=len(SEEDS)*len(SCENARIOS)
PAIRS=np.array(list(itertools.product(range(2,A),repeat=2))); P=len(PAIRS); aa,bb=PAIRS.T
ARMS=['global-composition','individual-composition','learned-composition','pair-table','hybrid','learned-library','shuffled-library','oracle-library']
PRIMARY=[('sparse','sequence','learned-library','hybrid'),('noise','sequence','learned-library','hybrid'),('clean','sequence','learned-library','shuffled-library'),('sparse','inverse','learned-library','hybrid'),('side-effects','equivalence','learned-library','global-composition'),('ambiguous','sequence','learned-library','individual-composition')]
LIMITS=['Fresh synthetic worlds; no natural text, names, or real-world semantics. State equality, entity identity, temporal boundaries and action IDs are provided.','Identity and one-action programs, composition, candidate enumeration and scoring are predefined. Which concrete programs are useful is learned, not the primitives themselves.','All targets and anchors are disjoint. Target pairs are never observed for fitting; all arms see the same anchor and target one-step observations and anchor pair traces, except the diagnostic oracle class labels. Baselines are intentionally different uses of those observations.','Prior Lab algorithm is reused on fresh seeds; this is not reuse of previously measured worlds or a test of natural-language transfer. Stage 2 consumes learned groups, transition banks and selected macros from stage 1.','Goal-only equivalence is diagnostic only. Full-state equality is not general synonymy or intent; path costs and transient changes are not modeled.','Pair predictions scored for all start states; target-local adaptation sees only early one-step probes. New objects may be outside learned groups.','Primary thresholds fixed before full execution: >=3 percentage points and unadjusted paired seed bootstrap lower bound >0; no multiplicity adjustment. Balanced accuracy for inverse/equivalence, ordinary accuracy for sequence. Non-equivalence uses false-positive subset on goal-only collisions.']

def make_world(seed,sc):
 r=np.random.default_rng(seed); perm=r.permutation(S); inv=np.argsort(perm); bits=((np.arange(S)[:,None]>>np.arange(3))&1).astype(int)
 order=r.permutation(np.arange(2,A)); goal=r.integers(3); other=(goal+1)%3; third=(goal+2)%3
 def step(axis,op,gate=None,side=False):
  x=bits.copy(); m=np.ones(S,bool) if gate is None else bits[:,gate[0]]==gate[1]
  if op==0:x[m,axis]=0
  if op==1:x[m,axis]=1
  if op==2:x[m,axis]=1-x[m,axis]
  if side:x[m,other]=1-x[m,other]
  return perm[x@(2**np.arange(3))][inv]
 templates=[]
 for g in range(G+1):
  tab=np.empty((A,S),int)
  tab[0]=step(third,g%2);tab[1]=step(other,0 if sc=='ambiguous' else (g//2)%2)
  ax=(goal+g%2)%3 if sc!='side-effects' else goal
  # Hidden programs include reusable short compositions, but the learner never sees their construction.
  ops=[step(ax,0),step(ax,1),step(ax,2),step(ax,2),step(ax,1,side=(sc=='side-effects' or g%2==1)),step(third,2)]
  if sc=='conditional':ops[3]=step(ax,2,gate=(third,g%2));ops[4]=step(ax,1,gate=(other,g%2))
  if g==G:ops=[step(int(r.integers(3)),int(r.integers(3)),side=bool(r.integers(2))) for _ in ops]
  for a,op in zip(order,ops):tab[a]=op
  templates.append(tab)
 templates=np.asarray(templates); types=np.repeat(np.arange(G),N//G);r.shuffle(types); target_types=r.integers(G,size=T)
 if sc=='novel':target_types[:T//2]=G
 truth=templates[target_types].copy()
 if sc=='exceptions':
  for i in range(T):truth[i,order[4]]=templates[(target_types[i]+1)%G,order[4]]
 noise=.20 if sc=='noise' else .02 if sc=='conditional' else 0.
 def obs(y):return int(r.integers(S)) if r.random()<noise else int(y)
 single=np.zeros((N,A,S,S),int); pair=np.zeros((N,P,S,S),int)
 for i,g in enumerate(types):
  t=templates[g]
  for a in range(A):
   for s in r.choice(S,3 if sc=='sparse' else S,replace=False):
    for _ in range(2 if sc=='noise' else 1):single[i,a,s,obs(t[a,s])]+=1
  for j,(a,b) in enumerate(PAIRS):
   for s in r.choice(S,1 if sc=='sparse' else 3,replace=False):pair[i,j,s,obs(t[b,t[a,s]])]+=1
 observations=[]
 for t in truth:
  probes=[(a,int(s)) for a in range(2) for s in r.choice(S,2,replace=False)]
  # A small budget of target-local evidence for one non-probe action, no pair outcomes.
  a=int(r.choice(np.arange(2,A)));probes += [(a,int(s)) for s in r.choice(S,2,replace=False)]
  observations.append([(a,s,obs(t[a,s])) for a,s in probes])
 # Goal projection only for diagnostic scoring: not given to learning algorithms.
 goal_projection=bits[inv,goal]
 return single,pair,types,target_types,truth,observations,goal_projection

def probs(c):return (c+.05)/(c.sum(-1,keepdims=True)+.05*S)
def cluster(c):
 p=probs(c); seen=c.sum(-1)>0; dist=np.ones((N,N));np.fill_diagonal(dist,0)
 for i in range(N):
  for j in range(i):
   share=seen[i]&seen[j]
   if share.sum()>=4:dist[i,j]=dist[j,i]=np.abs(p[i]-p[j]).sum(-1)[share].mean()/2
 groups=[[i] for i in range(N)]
 while len(groups)>1:
  d,i,j=min((float(dist[np.ix_(x,y)].mean()),i,j) for i,x in enumerate(groups) for j,y in enumerate(groups[:i]))
  if d>.20:break
  groups[j]+=groups[i];del groups[i]
 return groups

def bank(c,p,groups):return np.array([c[g].sum(0) for g in groups]),np.array([p[g].sum(0) for g in groups])
def weights(b,observations):
 w=np.zeros(len(b))
 for a,s,y in observations:w+=np.log(b[:,a,s,y])
 w-=w.max();w=np.exp(w);return w/w.sum()
def adapt(b,observations):
 # Same local adaptation for all models, independent of macro discovery.
 b=b.copy()
 for a,s,y in observations:
  b[:,a,s,:]*=.65;b[:,a,s,y]+=.35
 return b

def discover(c,p):
 """Candidate programs: identity or one action. Learn substitutions using anchor traces only."""
 b=probs(c); identity=np.broadcast_to(np.eye(S),(len(b),1,S,S)); candidates=np.concatenate([identity,b[:,2:]],axis=1)
 # candidate 0 = identity; 1..6 = an action. -1 = no shortening found.
 # Mean expected matching on observed outputs; penalty discourages unnecessary action programs.
 seen=p.sum(-1); denom=seen.sum(-1); score=np.einsum('gpsv,gksv->gpk',p,candidates)/np.maximum(denom[:,:,None],1)
 score[:,:,1:]-=.02
 best=score.argmax(-1); conf=np.take_along_axis(score,best[:,:,None],axis=-1)[...,0]
 mask=(conf>=.73)&((seen>0).sum(-1)>=3)&(denom>=4)
 return np.where(mask,best,-1),conf

def evaluate(b,p,w,observations,macros=None,mode='hybrid'):
 b=adapt(b,observations); composition=np.einsum('gpsv,gpvy->gpsy',b[:,aa],b[:,bb]); direct=probs(p); has=p.sum(-1)>0
 hybrid=np.where(has[:,:,:,None],.5*composition+.5*direct,composition)
 if mode=='compose':z=composition
 elif mode=='table':z=np.where(has[:,:,:,None],direct,1/S)
 else:z=hybrid.copy()
 if macros is not None:
  for g,j in zip(*np.where(macros>=0)):
   k=int(macros[g,j]); z[g,j]=np.eye(S) if k==0 else b[g,k+1]
 mixture=np.einsum('g,gpsy->psy',w,z)
 # For inverse: probability all observed states restore identity approximated using per-profile average; classify pair globally.
 inv=np.einsum('g,gp->p',w,np.mean(np.diagonal(z,axis1=-2,axis2=-1),axis=-1))
 # Single-step equality uses distributions; exact pair equality requires agreement over all states.
 eq=np.einsum('g,gp->p',w,np.mean(np.sum(b[:,aa]*b[:,bb],axis=-1),axis=-1))
 return mixture.argmax(-1),inv,eq

def actual(t,goal):
 seq=t[bb[:,None],t[aa]]; inv=(seq==np.arange(S)).all(-1);eq=(t[aa]==t[bb]).all(-1); goal_eq=(goal[t[aa]]==goal[t[bb]]).all(-1)
 return seq,inv,eq,goal_eq

def metric(pred,truth,group):
 if group=='sequence':return dict(exact=int((pred==truth).sum()),total=int(truth.size))
 if group=='non-equivalence':return dict(exact=int((~pred[truth]).sum()),total=int(truth.sum()))
 if group=='equivalence':pred=pred[...,aa!=bb];truth=truth[...,aa!=bb]
 return dict(exact=int((pred==truth).sum()),total=int(truth.size),tp=int((pred&truth).sum()),tn=int((~pred&~truth).sum()),positive=int(truth.sum()),negative=int((~truth).sum()))

def one(seed,sc,index=1,progress=False):
 if progress:emit('LAB_RUN',dict(index=index,total=TOTAL,arm=sc,seed=seed))
 c,p,types,tt,truth,obs,goal=make_world(seed,sc); groups=cluster(c);lc,lp=bank(c,p,groups); lb=probs(lc); macros,conf=discover(lc,lp)
 rng=np.random.default_rng(seed+112); shuffled=macros.copy(); valid=shuffled>=0
 for g in range(len(shuffled)):
  idx=np.flatnonzero(valid[g]);shuffled[g,idx]=rng.permutation(shuffled[g,idx])
 oc,op=bank(c,p,[np.where(types==g)[0] for g in range(G)]); ob=probs(oc); om,_=discover(oc,op)
 gc,gp=bank(c,p,[list(range(N))]);gb=probs(gc); ib=probs(c)
 if progress:emit('LAB_PROGRESS',dict(step=1,steps=STEPS))
 raw={a:[] for a in ARMS}; y=[actual(t,goal) for t in truth]; target_weights=[]
 for i,o in enumerate(obs):
  w=weights(lb,o);target_weights.append(w.tolist());near=weights(ib,o); nw=np.zeros(N);nw[near.argmax()]=1
  ow=np.eye(G)[tt[i]] if tt[i]<G else weights(ob,o)
  models={'global-composition':(gb,gp,np.ones(1),None,'compose'),'individual-composition':(ib,p,nw,None,'compose'),'learned-composition':(lb,lp,w,None,'compose'),'pair-table':(lb,lp,w,None,'table'),'hybrid':(lb,lp,w,None,'hybrid'),'learned-library':(lb,lp,w,macros,'hybrid'),'shuffled-library':(lb,lp,w,shuffled,'hybrid'),'oracle-library':(ob,op,ow,om,'hybrid')}
  for a,(b,pp,ww,m,mode) in models.items():raw[a].append(evaluate(b,pp,ww,o,m,mode))
 if progress:emit('LAB_PROGRESS',dict(step=2,steps=STEPS))
 seq,inv,eq,goal_eq=map(np.asarray,zip(*y)); collision=goal_eq&~eq; arms={}
 for a,rs in raw.items():
  ps,pi,pe=map(np.asarray,zip(*rs)); ip=pi>=.85;ep=pe>=.70
  arms[a]=dict(groups={'sequence':metric(ps,seq,'sequence'),'inverse':metric(ip,inv,'inverse'),'equivalence':metric(ep,eq,'equivalence'),'non-equivalence':metric(ep,collision,'non-equivalence')},predictions={'sequence':ps.tolist(),'inverse_score':pi.tolist(),'equivalence_score':pe.tolist()})
 if progress:emit('LAB_PROGRESS',dict(step=3,steps=STEPS))
 return dict(seed=seed,scenario=sc,arm=sc,status='complete',anchor_types=types.tolist(),target_types=tt.tolist(),anchor_single_sparse=np.column_stack((*np.nonzero(c),c[np.nonzero(c)])).tolist(),anchor_pair_sparse=np.column_stack((*np.nonzero(p),p[np.nonzero(p)])).tolist(),learned_groups=groups,learned_profiles=lb.round(7).tolist(),macro_codes=macros.tolist(),macro_confidence=conf.round(7).tolist(),shuffled_macros=shuffled.tolist(),target_observations=obs,target_weights=target_weights,truth={'sequence':seq.tolist(),'inverse':inv.tolist(),'equivalence':eq.tolist(),'goal_collision':collision.tolist(),'goal_projection':goal.tolist()},arms=arms,tests={'final':{'groups':{'all':arms['learned-library']['groups']['sequence']}}})

def score(m,k):
 if k in ('inverse','equivalence'):return .5*(m['tp']/m['positive']+m['tn']/m['negative']) if m['positive'] and m['negative'] else None
 return m['exact']/m['total'] if m['total'] else None

def summarize(runs):
 ag=[]; pairs=[];r=np.random.default_rng(564); comps=[('learned-library','hybrid'),('learned-library','learned-composition'),('learned-library','pair-table'),('learned-library','shuffled-library'),('learned-library','individual-composition'),('learned-library','global-composition'),('learned-composition','global-composition')]
 for sc in SCENARIOS:
  rs=[x for x in runs if x['scenario']==sc]
  if not rs:continue
  for k in ('sequence','inverse','equivalence','non-equivalence'):
   for a in ARMS:
    ms=[x['arms'][a]['groups'][k] for x in rs];m={v:sum(x[v] for x in ms) for v in ms[0]};ag.append(dict(scenario=sc,group=k,arm=a,**m,score=score(m,k)))
   for a,b in comps:
    vs=[(score(x['arms'][a]['groups'][k],k),score(x['arms'][b]['groups'][k],k)) for x in rs];d=np.asarray([u-v for u,v in vs if u is not None and v is not None]);
    if len(d)==0:continue
    lo,hi=np.quantile(d[r.integers(len(d),size=(2000,len(d)))].mean(1),[.025,.975]);pairs.append(dict(scenario=sc,group=k,a=a,b=b,n=len(d),difference=float(d.mean()),ci95=[float(lo),float(hi)],primary=(sc,k,a,b) in PRIMARY,practical_positive=bool(d.mean()>=.03 and lo>0)))
 return dict(aggregates=ag,paired_seed_bootstrap=pairs,primary=PRIMARY,conclusion='Pratik eşik +3 puan ve eşli seed bootstrap alt sınırı >0; çoklu sınama düzeltmesi yok.')

def run(path,plan=None,progress=True):
 start=time.monotonic();o=dict(version='iliskilerin-dogusu-1',display_name='İlişkilerin Doğuşu Vardiyası',experiment='İlişkilerin Doğuşu Vardiyası',state='running',config=dict(seeds=SEEDS,scenarios=SCENARIOS,arms=ARMS,steps=STEPS,primary=PRIMARY,limitations=LIMITS),runs=[])
 try:
  for i,(seed,sc) in enumerate(plan if plan is not None else itertools.product(SEEDS,SCENARIOS),1):
   o['runs'].append(one(seed,sc,i,progress))
   if i%128==0:save(path,o)
  o['summary']=summarize(o['runs']);o['state']='complete'
 except BaseException as e:o['state']='error';o['error']=repr(e);raise
 finally:o['elapsed_seconds']=time.monotonic()-start;save(path,o)

def selftest():
 with tempfile.TemporaryDirectory() as d:
  p=os.path.join(d,'r.json');run(p,list(itertools.product([71,72],SCENARIOS)),False);o=json.load(open(p));assert len(o['runs'])==16 and o['state']=='complete'
  for z in o['runs']:
   assert sorted(sum(z['learned_groups'],[]))==list(range(N));assert np.allclose(np.asarray(z['learned_profiles']).sum(-1),1,atol=1e-6)
   m=np.asarray(z['macro_codes']);sh=np.asarray(z['shuffled_macros']);assert np.array_equal(m>=0,sh>=0);assert all(sorted(a)==sorted(b) for a,b in zip(m.tolist(),sh.tolist()))
   y=z['truth']
   for a,v in z['arms'].items():
    p=v['predictions']; checks={'sequence':metric(np.asarray(p['sequence']),np.asarray(y['sequence']),'sequence'),'inverse':metric(np.asarray(p['inverse_score'])>=.85,np.asarray(y['inverse']),'inverse'),'equivalence':metric(np.asarray(p['equivalence_score'])>=.70,np.asarray(y['equivalence']),'equivalence'),'non-equivalence':metric(np.asarray(p['equivalence_score'])>=.70,np.asarray(y['goal_collision']),'non-equivalence')};assert checks==v['groups']
  # Known identity program must be found from matching observed outcomes; no traces => no macro.
  c=np.zeros((1,A,S,S),int); c[:]=np.eye(S,dtype=int)*4;p=np.broadcast_to(np.eye(S,dtype=int)*4,(1,P,S,S)).copy();m,_=discover(c,p);assert np.all(m==0);m,_=discover(c,p*0);assert np.all(m==-1)
  print('16 worlds / 128 arm evaluations; raw scores, macro permutation, identity and empty-data controls verified')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--output');p.add_argument('--self-test',action='store_true');a=p.parse_args()
 if a.self_test:selftest()
 elif a.output and a.steps==STEPS:run(a.output)
 else:raise SystemExit('Expected --steps 3 --output path')
