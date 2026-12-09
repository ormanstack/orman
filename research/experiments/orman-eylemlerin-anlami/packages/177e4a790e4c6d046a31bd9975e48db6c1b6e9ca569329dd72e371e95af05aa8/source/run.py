"""Learn anonymous state transitions, object profiles and their compositional relations."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,itertools,json,time,tempfile
import numpy as np
from run_helpers import emit,save
SEEDS=list(range(130000,130128)); SCENARIOS=['clean','sparse','noise','ambiguous','overlap','conditional','exceptions','novel']; TOTAL=len(SEEDS)*len(SCENARIOS);STEPS=3
S=8; A=6; G=4; N=16; T=6
ARMS=['global','local','individual','learned','permuted','oracle','random-query','info-query','independent-chain']
# action 0,1: initial observations; 2: question; 3..5: held-out actions.
TEST=np.array([(a,s) for a in range(3,A) for s in range(S)])
SEQ=np.array([(a,b,s) for a in range(3,A) for b in range(3,A) if a!=b for s in range(S)])
EQUIV=np.array([(a,b,s) for a in range(3,A) for b in range(a+1,A) for s in range(S)])
PRIMARY=[('clean','transition','learned','global'),('clean','transition','learned','permuted'),('noise','transition','learned','individual'),('ambiguous','sequence','learned','independent-chain'),('ambiguous','transition','info-query','random-query'),('overlap','equivalence','learned','global'),('conditional','inverse','learned','global')]
LIMITS=['Synthetic finite worlds; anonymous state IDs, action IDs, object identity, observation boundaries and state equality are supplied. No natural language or actual world perception. State IDs permuted per seed.','Clustering algorithm, matching, composition, equivalence and reversal tests are programmed operators, not spontaneously discovered relation types. Only learned profile membership, transition predictions and particular relations are inferred.','Same start-state and end-state outcome is operational equivalence only, not semantic synonymy. Reversal is restoration of observed state, not necessarily linguistic antonymy.','Anchors and target objects disjoint. No target observations of actions 3–5. Question pool is action 2, budget two states. Target test outcomes never used for fitting or selection.','Oracle receives class membership of known types and is diagnostic; novel/exception behavior may violate class structure. Intervention swaps profile likelihood association with predictions, retains priors. Identity fallback is a simple no-transfer baseline.','MI maximizes information about existing profiles, not free question generation or guaranteed utility; teacher noise modeled by empirical smoothing, not separately identified. Outside-family errors can remain overconfident.','Paired bootstrap per scenario, unadjusted intervals; practical +3pp and lower CI >0. No private data. No claim of natural Turkish generalization.']
def world(seed,scenario):
 r=np.random.default_rng(seed); perm=r.permutation(S); inv=np.argsort(perm); bits=((np.arange(S)[:,None]>>np.arange(3))&1).astype(int)
 # Hidden type/action program (axis, operation, optional gating). No program supplied to learner.
 prog=r.integers(0,3,(G+1,A,3)); prog[:,:,1]=r.integers(0,4,(G+1,A));
 # Give early probes meaningful yet potentially ambiguous signatures, randomize their axis/direction.
 axis=int(r.integers(3)); axes=[axis,(axis+1)%3]; flip=r.integers(0,2,2)
 for g in range(G):
  for a in range(2):
   bit=(g>>a)&1
   if scenario=='ambiguous' and a==1:bit=0
   prog[g,a,:2]=[axes[a],1+(bit^int(flip[a]))]
 # In overlap, actions share properties across different subsets of types, not a strict semantic partition.
 if scenario=='overlap':
  prog[2,3]=prog[0,3];prog[3,3]=prog[1,3];prog[1,4]=prog[0,4];prog[3,4]=prog[2,4]
 # Some worlds contain genuine inverse and equivalent behavior, with no labels for either.
 for g in range(G+1):
  if g%2==0:prog[g,4]=prog[g,3]
  else:prog[g,4,:2]=[prog[g,3,0],3];prog[g,3,1]=3
 def table(p):
  out=np.empty((A,S),int)
  for a,(ax,op,gate) in enumerate(p):
   x=bits.copy(); mask=np.ones(S,bool)
   if scenario=='conditional' and a>=3:mask=bits[:,(ax+1)%3]==(gate%2)
   if op==1:x[mask,ax]=0
   elif op==2:x[mask,ax]=1
   elif op==3:x[mask,ax]=1-x[mask,ax]
   out[a]=perm[(x@(2**np.arange(3)))][inv]
  return out
 templates=np.array([table(p) for p in prog]); at=np.repeat(np.arange(G),N//G);r.shuffle(at);tt=r.integers(0,G,T)
 if scenario=='novel':tt[:T//2]=G
 truth=templates[tt].copy()
 if scenario=='exceptions':
  for i in range(T):truth[i,5]=templates[(int(tt[i])+1)%G,5]
 noise=.22 if scenario=='noise' else .02 if scenario=='conditional' else 0.
 def observe(y):return int(r.integers(S)) if r.random()<noise else int(y)
 counts=np.zeros((N,A,S,S),int)
 for i,g in enumerate(at):
  for a in range(A):
   for s in range(S):
    if scenario=='sparse' and r.random()<.55:continue
    for _ in range(3 if scenario=='noise' else 1):counts[i,a,s,observe(templates[g,a,s])]+=1
 # same initial probe schedule per target, avoid test/query actions.
 obs=[];answers=[]
 for t in truth:
  probes=[(a,int(s)) for a in range(2) for s in r.choice(S,2,replace=False)]
  obs.append([(a,s,observe(t[a,s])) for a,s in probes]);answers.append([observe(t[2,s]) for s in range(S)])
 return counts,at,tt,truth,obs,np.array(answers),noise

def probs(c):
 # Modest fixed smoothing, uniform if unobserved.
 return (c+.08)/(c.sum(-1,keepdims=True)+.08*S)
def clusters(c):
 # Average-link agglomeration on overlapping observed conditions, with a fixed disagreement cutoff.
 # Never read latent classes or target data. No minimum/maximum category count.
 p=probs(c);seen=c.sum(-1)>0; dist=np.ones((N,N));np.fill_diagonal(dist,0)
 for i in range(N):
  for j in range(i):
   shared=seen[i]&seen[j]
   if shared.sum()>=4:dist[i,j]=dist[j,i]=np.abs(p[i]-p[j]).sum(-1)[shared].mean()/2
 groups=[[i] for i in range(N)]
 while len(groups)>1:
  d,i,j=min((float(dist[np.ix_(x,y)].mean()),i,j) for i,x in enumerate(groups) for j,y in enumerate(groups[:i]))
  if d>.13:break
  groups[j]+=groups[i];del groups[i]
 return groups

def weights(bank,observations):
 w=np.zeros(len(bank))
 for a,s,y in observations:w+=np.log(bank[:,a,s,y])
 w-=w.max();w=np.exp(w);return w/w.sum()
def query(bank,obs,ans,r,kind):
 obs=list(obs);used=[]
 for _ in range(2):
  w=weights(bank,obs);available=[s for s in range(S) if s not in used]
  if kind=='random':s=int(r.choice(available))
  else:
   # mutual information I(profile; response) = total entropy - within-profile entropy
   p=bank[:,2,available,:];mix=np.einsum('g,gsy->sy',w,p)
   H=lambda x:-np.sum(x*np.log(np.maximum(x,1e-30)),axis=-1)
   mi=H(mix)-np.einsum('g,gs->s',w,H(p));s=available[int(np.argmax(mi))]
  used.append(s);obs.append((2,s,int(ans[s])))
 return weights(bank,obs),[(s,int(ans[s])) for s in used]
def prediction(bank,w,independent=False):
 marginal=np.einsum('g,gasy->asy',w,bank)
 trans=marginal[TEST[:,0],TEST[:,1]]
 aa,bb,ss=SEQ.T; a,b,s=EQUIV.T
 if independent:
  seq=np.einsum('ni,nij->nj',marginal[aa,ss],marginal[bb]);eq=np.sum(marginal[a,s]*marginal[b,s],axis=-1)
 else:
  seq=np.einsum('g,gni,gnij->nj',w,bank[:,aa,ss,:],bank[:,bb,:,:]);eq=np.einsum('g,gny,gny->n',w,bank[:,a,s,:],bank[:,b,s,:])
 return dict(transition=trans,sequence=seq,equivalence=eq,inverse=seq[np.arange(len(SEQ)),ss])
def real(t):
 a,b,s=SEQ.T;x=t[b,t[a,s]];aa,bb,ss=EQUIV.T
 return dict(transition=t[TEST[:,0],TEST[:,1]],sequence=x,equivalence=t[aa,ss]==t[bb,ss],inverse=x==s)
def metrics(p,y):
 out={}
 for k in y:
  v=p[k]; truth=y[k];pred=v.argmax(-1) if k in ('transition','sequence') else v>=.5
  m=dict(exact=int((pred==truth).sum()),total=int(truth.size))
  if k in ('equivalence','inverse'):m.update(positive=int(truth.sum()),negative=int((~truth).sum()),tp=int((pred&truth).sum()),tn=int((~pred&~truth).sum()),brier_sum=float(((v-truth)**2).sum()))
  out[k]=m
 return out

def one(seed,sc,index=1,progress=False):
 if progress:emit('LAB_RUN',dict(index=index,total=TOTAL,arm=sc,seed=seed))
 c,at,tt,truth,obs,answers,noise=world(seed,sc);r=np.random.default_rng(seed+555);groups=clusters(c)
 learned=probs(np.array([c[g].sum(0) for g in groups])); individual=probs(c); global_bank=probs(c.sum(0)[None]); oracle=probs(np.array([c[at==g].sum(0) for g in range(G)])); local=np.eye(S)[None,None,:,:].repeat(A,axis=1)*.90+.10/S
 # Ensure no fixed points by cyclic rotation of randomly ordered cluster IDs.
 order=r.permutation(len(groups));permutation=np.empty(len(groups),int);permutation[order]=np.roll(order,1)
 if progress:emit('LAB_PROGRESS',dict(step=1,steps=STEPS))
 raw={k:[] for k in ARMS};queries={k:[] for k in ('random-query','info-query')};target_weights=[]; y={k:[] for k in real(truth[0])}
 for i,t in enumerate(truth):
  o=obs[i];w=weights(learned,o);target_weights.append(w.tolist());wr,qr=query(learned,o,answers[i],r,'random');wi,qi=query(learned,o,answers[i],r,'info');queries['random-query'].append(qr);queries['info-query'].append(qi)
  near=weights(individual,o); nearest=np.zeros(len(near));nearest[np.argmax(near)]=1
  wo=np.eye(G)[tt[i]] if tt[i]<G else weights(oracle,o)
  models={'global':(global_bank,np.ones(1),False),'local':(local,np.ones(1),False),'individual':(individual,nearest,False),'learned':(learned,w,False),'permuted':(learned[permutation],w,False),'oracle':(oracle,wo,False),'random-query':(learned,wr,False),'info-query':(learned,wi,False),'independent-chain':(learned,w,True)}
  for k,(b,v,ind) in models.items():raw[k].append(prediction(b,v,ind))
  for k,v in real(t).items():y[k].append(v)
 y={k:np.array(v) for k,v in y.items()}
 if progress:emit('LAB_PROGRESS',dict(step=2,steps=STEPS))
 arms={}
 for k,rows in raw.items():
  p={v:np.array([z[v] for z in rows]) for v in y};arms[k]=dict(groups=metrics(p,y),predictions={v:(p[v].argmax(-1).tolist() if v in ('transition','sequence') else p[v].tolist()) for v in y})
 if progress:emit('LAB_PROGRESS',dict(step=3,steps=STEPS))
 m=arms['learned']['groups']['transition'];return dict(seed=seed,scenario=sc,arm=sc,status='complete',anchor_counts=c.tolist(),anchor_types=at.tolist(),target_types=tt.tolist(),target_observations=obs,query_answers=answers.tolist(),learned_groups=groups,learned_profiles=learned.tolist(),target_weights=target_weights,intervention=permutation.tolist(),questions=queries,truth={k:v.tolist() for k,v in y.items()},arms=arms,tests=dict(final=dict(groups=dict(all=m))))
def score(m,k):return m['exact']/m['total'] if k in ('transition','sequence') else .5*(m['tp']/m['positive']+m['tn']/m['negative']) if m['positive'] and m['negative'] else None
def summarize(runs):
 out=[];pairs=[];r=np.random.default_rng(55)
 comps=[('learned','global'),('learned','individual'),('learned','permuted'),('learned','independent-chain'),('info-query','random-query'),('info-query','learned'),('oracle','learned')]
 for sc in SCENARIOS:
  rs=[z for z in runs if z['scenario']==sc]
  if not rs:continue
  for k in ('transition','sequence','equivalence','inverse'):
   for a in ARMS:
    ms=[z['arms'][a]['groups'][k] for z in rs];m={v:sum(x[v] for x in ms) for v in ms[0]};out.append(dict(scenario=sc,group=k,arm=a,**m,accuracy=m['exact']/m['total'],score=score(m,k)))
   for a,b in comps:
    vals=[(score(z['arms'][a]['groups'][k],k),score(z['arms'][b]['groups'][k],k)) for z in rs];d=np.array([x-y for x,y in vals if x is not None and y is not None]);
    if not len(d):continue
    lo,hi=np.quantile(d[r.integers(len(d),size=(4000,len(d)))].mean(1),[.025,.975]);pairs.append(dict(scenario=sc,group=k,a=a,b=b,n=len(d),difference=float(d.mean()),ci95=[float(lo),float(hi)],primary=(sc,k,a,b) in PRIMARY,practical_positive=bool(d.mean()>=.03 and lo>0)))
 return dict(aggregates=out,paired_seed_bootstrap=pairs,primary=PRIMARY,conclusion='Eşli seed farkı +3 puan ve CI alt sınırı >0; ikili ilişkilerde dengeli doğruluk. Çoklu sınama düzeltmesi yok.')
def run(path,plan=None,progress=True):
 start=time.monotonic();o=dict(version='eylemlerin-anlami-1',display_name='Eylemlerin Anlamı Vardiyası',experiment='Eylemlerin Anlamı Vardiyası',state='running',config=dict(seeds=SEEDS,scenarios=SCENARIOS,arms=ARMS,steps=STEPS,primary=PRIMARY,limitations=LIMITS),runs=[])
 try:
  for i,(seed,sc) in enumerate(plan if plan is not None else itertools.product(SEEDS,SCENARIOS),1):
   o['runs'].append(one(seed,sc,i,progress))
   if i%128==0:save(path,o)
  o['summary']=summarize(o['runs']);o['state']='complete'
 except BaseException as e:o['state']='error';o['error']=repr(e);raise
 finally:o['elapsed_seconds']=time.monotonic()-start;save(path,o)
def selftest():
 with tempfile.TemporaryDirectory() as d:
  p=os.path.join(d,'r.json');run(p,list(itertools.product([17,18],SCENARIOS)),False);o=json.load(open(p));assert len(o['runs'])==16 and o['state']=='complete'
  for z in o['runs']:
   c,at,tt,t,obs,ans,_=world(z['seed'],z['scenario']);assert sorted(sum(z['learned_groups'],[]))==list(range(N));assert all(a<2 for rows in obs for a,s,y in rows);assert np.all(TEST[:,0]>=3) and np.all(SEQ[:,:2]>=3)
   for rows in z['questions'].values():
    for i,row in enumerate(rows):assert len(row)==2 and len({s for s,y in row})==2 and all(y==ans[i,s] for s,y in row)
   for name,x in z['arms'].items():
    for k,values in x['predictions'].items():
     pred=np.array(values);y=np.array(z['truth'][k]);pred=pred if k in ('transition','sequence') else pred>=.5;assert int((pred==y).sum())==x['groups'][k]['exact'];assert pred.size==x['groups'][k]['total']
   assert z['arms']['learned']['predictions']['transition']==z['arms']['independent-chain']['predictions']['transition']
   assert np.allclose(np.array(z['learned_profiles']).sum(-1),1)
  # Exact deterministic transition and composition check, including inverse.
  b=np.eye(S)[np.tile(np.arange(S),(A,1))][None]; b[0,3]=np.eye(S)[np.arange(S)^1];b[0,4]=b[0,3]
  p=prediction(b,np.ones(1));y=real(b[0].argmax(-1));assert all(m['exact']==m['total'] for m in metrics(p,y).values())
  print('16 worlds, 144 arm evaluations; disjoint action holdouts, query budgets, raw counts, exact sequence and reversal verified.')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--output');p.add_argument('--self-test',action='store_true');a=p.parse_args()
 if a.self_test:selftest()
 elif a.output and a.steps==STEPS:run(a.output)
 else:raise SystemExit('Expected --steps 3 --output path')
