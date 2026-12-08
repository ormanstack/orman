"""Search over composable primitives under noisy evidence; no real-world training."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import argparse,itertools,json,math,time
import numpy as np
from run_helpers import emit,save
X=np.array(list(itertools.product((0,1),repeat=7)),dtype=np.int8)
A=np.concatenate([(X@X.T)%2,1-(X@X.T)%2],axis=0).astype(np.int8)
PAIRS=list(itertools.combinations(range(7),2)); F=np.array([X[:,i]*X[:,j] for i,j in PAIRS],dtype=np.int8)
GROUPS=[()]+[(i,) for i in range(len(F))]+list(itertools.combinations(range(len(F)),2)); G=len(GROUPS); N=len(A)
# Each group contains all affine base rules; cache bit-packed representation for memory-efficient scoring.
H=np.array([A if not g else A^np.bitwise_xor.reduce(F[list(g)],axis=0) for g in GROUPS],dtype=np.int8)
BITS=np.array([int(x).bit_count() for x in range(256)],dtype=np.uint8)
# Candidate prediction and masks packed into 16 bytes for all 128 input points.
PACK=np.packbits(H,axis=-1); del H
RATES=np.array([.05,.2,.35,.5,.65,.8,.95]); LR=np.log(RATES); LG=np.log1p(-RATES)
TABLE=np.full((49,49),-np.inf)
for n in range(49):
 for e in range(n+1):TABLE[n,e]=np.logaddexp.reduce(e*LR+(n-e)*LG)-math.log(len(RATES))
PATS=np.array(list(itertools.product((0,1),repeat=3)),dtype=np.int8); NULL={}
for copy,cols in [(False,[0,1,2]),(True,[0,2])]:
 g=np.array(list(itertools.product(RATES,repeat=len(cols))));p=PATS[:,cols];p0=np.prod(np.where(p[None,:,:]==1,g[:,None,:],1-g[:,None,:]),axis=2);p1=np.prod(np.where(p[None,:,:]==0,g[:,None,:],1-g[:,None,:]),axis=2);NULL[copy]=np.log((p0+p1)/2)
SCENARIOS=['affine-clean','affine-noisy','known-pair','new-pair','two-disjoint','two-shared','cubic-outside','random-truth','random-sources','partial-copy']; SEEDS=range(85000,85064); ANCHORS=[4,8]; CHECK=[24,48]; ARMS=['fixed','all-single','beam','beam-split','exhaustive']; TOTAL=len(SEEDS)*len(SCENARIOS)*len(ANCHORS); STEPS=len(CHECK)
KNOWN=[PAIRS.index(p) for p in [(0,1),(2,3),(4,5)]]; SINGLE=np.arange(1,22); FIXED=np.array([0]+[i+1 for i in KNOWN]); ALL_SINGLE=np.arange(22); FULL=np.arange(G)
CONFIG={s:[.2,.35,.2] for s in SCENARIOS};CONFIG['affine-clean']=[.05]*3;CONFIG['random-sources']=[.5]*3;CONFIG['partial-copy']=[.8,.8,.2]
def world(seed,s):
 r=np.random.default_rng(seed);order=r.permutation(128);gold,pool,test=order[:8],order[8:56],order[56:];h=int(r.integers(N));y=A[h].copy();group=[]
 if s=='known-pair':group=[int(r.choice(KNOWN))]
 if s=='new-pair':group=[int(r.choice([i for i in range(21) if i not in KNOWN]))]
 if s in ('two-disjoint','two-shared','partial-copy'):
  choices=[g for g in GROUPS if len(g)==2 and (len(set(PAIRS[g[0]])&set(PAIRS[g[1]]))==(1 if s=='two-shared' else 0))];group=list(choices[int(r.integers(len(choices)))])
 for i in group:y^=F[i]
 if s=='cubic-outside':y^=X[:,0]*X[:,2]*X[:,6]
 if s=='random-truth':y=r.integers(0,2,128,dtype=np.int8)
 err=(r.random((48,3))<CONFIG[s]).astype(np.int8)
 if s=='partial-copy':cp=r.random(48)<.65;err[cp,1]=err[cp,0]
 return dict(gold=gold,pool=pool,test=test,gold_truth=y[gold],truth=y[test],obs=y[pool,None]^err,group=group,group_defined=s not in ('cubic-outside','random-truth'))
def masked(ind,vals=None):
 x=np.zeros(128,dtype=np.uint8);x[ind]=1 if vals is None else vals;return np.packbits(x)
def likelihood(w,idx,k,groups):
 pool=w['pool'][idx];obs=w['obs'][idx];n=len(pool);p=PACK[groups];mask=masked(pool);ls=[]
 for j in range(3):
  o=masked(pool,obs[:,j]);e=BITS[(p^o)&mask].sum(-1,dtype=np.int16);ls.append(TABLE[n,e])
 l=ls[0]+ls[1]+ls[2]+math.log(.75);counts=np.bincount(obs@np.array([4,2,1]),minlength=8)
 null=np.logaddexp.reduce(NULL[False]@counts)-math.log(len(NULL[False]))+math.log(.75)
 if np.all(obs[:,0]==obs[:,1]):
  l=np.logaddexp(l,ls[0]+ls[2]+math.log(.25));null=np.logaddexp(null,np.logaddexp.reduce(NULL[True]@counts)-math.log(len(NULL[True]))+math.log(.25))
 if k:
  gm=masked(w['gold'][:k]);gv=masked(w['gold'][:k],w['gold_truth'][:k]);l=np.where(np.any(((p^gv)&gm)!=0,axis=-1),-np.inf,l)
 return l,float(null-k*math.log(2))
def propose(scores):
 # Uniform affine prior within groups, all singles considered; four best single groups expanded to pairs.
 z=np.logaddexp.reduce(scores[1:22],axis=1)-math.log(N);top=set(np.argsort(-z,kind='stable')[:4].tolist());return np.array([i for i,g in enumerate(GROUPS) if len(g)<2 or any(j in top for j in g)])
def infer(l,null,groups,test):
 z=l.copy();degrees=np.array([len(GROUPS[i]) for i in groups]);prior=np.array([.5,.25,.25]) if np.any(degrees==2) else np.array([.5,.5]);
 for d,pr in enumerate(prior):z[degrees==d]+=math.log(.75*pr)-math.log(int((degrees==d).sum())*N)
 ln=null+math.log(.25);den=np.logaddexp(np.logaddexp.reduce(z.ravel()),ln);pn=float(np.exp(ln-den));q=np.exp(z-den);p=np.full(len(test),.5*pn)
 # dot weighted predictions in group batches; avoid creating full unpacked bank for every method.
 for i in range(0,len(groups),16):
  pred=np.unpackbits(PACK[groups[i:i+16]],axis=-1)[...,test];p+=np.einsum('ij,ijk->k',q[i:i+16],pred,optimize=False)
 p=np.clip(p,0,1);p=np.where(np.abs(p-.5)<1e-12,.5,p);return p,pn

def metric(w,p,pn,groups,n,used,proposals):
 y=w['truth'];v=(p>=.5).astype(int);ok=v==y;sel=np.maximum(p,1-p)>=.9;g=tuple(w['group']);return dict(budget=n,posterior_support=used,proposal_groups=proposals,groups=len(groups),true_group_included=(bool(g in [GROUPS[i] for i in groups]) if w['group_defined'] else None),correct=int(ok.sum()),total=len(y),selected_total=int(sel.sum()),selected_correct=int((sel&ok).sum()),brier=float(np.mean((p-y)**2)),null_mass=pn,predictions=v.tolist(),probabilities=p.tolist())
def one(seed,s,k,index=1,live=False):
 w=world(seed,s);r=dict(seed=seed,scenario=s,anchors=k,arm=f'{s}-{k}',status='complete',data={j:v.tolist() if isinstance(v,np.ndarray) else v for j,v in w.items()},arms={a:dict(rows=[]) for a in ARMS});assert not(set(w['test'])&set(np.r_[w['gold'],w['pool']]))
 if live:emit('LAB_RUN',dict(index=index,total=TOTAL,arm=f'{s}-{k}',seed=seed))
 for i,n in enumerate(CHECK,1):
  # Full bank used only for exhaustive comparator. Beam only scores singleton proposals and chosen pair groups logically; full scores reused for speed.
  full,nu=likelihood(w,np.arange(n),k,FULL);beam=propose(full[:22]);proposal,_=likelihood(w,np.arange(n//2),0,ALL_SINGLE);split=propose(proposal);sl,snu=likelihood(w,np.arange(n//2,n),k,split)
  for a,gr,l,nn,used,prop in [('fixed',FIXED,full[FIXED],nu,n,0),('all-single',ALL_SINGLE,full[ALL_SINGLE],nu,n,0),('beam',beam,full[beam],nu,n,21),('beam-split',split,sl,snu,n//2,21),('exhaustive',FULL,full,nu,n,0)]:
   p,pn=infer(l,nn,gr,w['test']);m=metric(w,p,pn,gr,n,used,prop);assert np.isfinite(p).all() and ((p>=.5)==np.array(m['predictions'])).all();r['arms'][a]['rows'].append(m)
  if live:emit('LAB_PROGRESS',dict(step=i,steps=STEPS))
 m=r['arms']['beam']['rows'][-1];b=r['arms']['fixed']['rows'][-1];e=r['arms']['exhaustive']['rows'][-1];r['tests']=dict(final=dict(groups=dict(all=dict(exact=m['correct'],total=m['total']))))
 if live:emit('LAB_LIVE',dict(run=index,step=STEPS,phase='final',metrics={j:dict(correct=c,total=t) for j,c,t in [('beam',m['correct'],m['total']),('fixed',b['correct'],b['total']),('exhaustive',e['correct'],e['total']),('falseaccept',m['selected_total']-m['selected_correct'],m['total'])]}))
 return r

def run(path,plan=None,live=True):
 t=time.monotonic();r=dict(version='kuralin-kesfi-1',experiment='Kuralın Keşfi',display_name='Kuralın Keşfi',state='running',config=dict(seeds=list(SEEDS),scenarios=SCENARIOS,anchors=ANCHORS,arms=ARMS,checkpoints=CHECK,deadline_seconds=None,limitations=['Binary affine basis and 21 pairwise products supplied. Up to 2 interactions, cubic outside. Beam picks 4 single groups by marginal evidence; no independent invention of primitives.','Same observed inputs and clean anchors per comparison; split proposes from first half with no anchors, fits second half with anchors, others use all. Split differs in effective fitting budget. Prior normalized within selected degree groups; adaptive selection reuses data except split. No calibration guarantee.','Independent/exact-copy model, partial-copy outside. Shared full bank computation for exhaustive comparator; search counts logical only, not wall-time savings.','64 independent paired seeds. Final inputs disjoint. Random truth group field not meaningful. No natural language.']),runs=[])
 try:
  for i,(seed,s,k) in enumerate(plan if plan is not None else itertools.product(SEEDS,SCENARIOS,ANCHORS),1):
   r['runs'].append(one(seed,s,k,i,live))
   if i%64==0:save(path,r)
  r['state']='complete'
 except BaseException as ex:r['state']='error';r['error']=repr(ex);raise
 finally:r['elapsed_seconds']=time.monotonic()-t;save(path,r)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',nargs='?',default='fresh');p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--output');p.add_argument('--self-test',action='store_true');a=p.parse_args()
 if a.self_test:
  import tempfile
  with tempfile.TemporaryDirectory() as t:
   f=os.path.join(t,'r.json');run(f,list(itertools.product([123],SCENARIOS,[4])),False);r=json.load(open(f));assert r['state']=='complete' and len(r['runs'])==10
   for row in r['runs']:
    for arm in row['arms'].values():
     for m in arm['rows']:
      y=np.array(row['data']['truth']);p=np.array(m['probabilities']);ok=(p>=.5)==y;sel=np.maximum(p,1-p)>=.9;assert m['correct']==ok.sum() and m['selected_total']==sel.sum() and m['selected_correct']==(ok&sel).sum() and np.isclose(m['brier'],np.mean((p-y)**2))
   print('10 worlds, 50 arms, 100 checkpoints; passed')
 elif a.output and a.steps==STEPS:run(a.output)
 else:raise SystemExit('Expected --steps 2 --output path')
