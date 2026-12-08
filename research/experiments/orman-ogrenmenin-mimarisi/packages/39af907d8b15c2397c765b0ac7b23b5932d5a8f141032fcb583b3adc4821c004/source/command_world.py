"""Exact factorized Bayesian learner: lexical roles and ternary state functions.
No word role, true assignment, or final response supplied to learner.
"""
import itertools as it
import numpy as np
PAIRS=list(it.combinations(range(6),2)); POW=3**np.arange(3); STATES=(np.arange(27)[:,None]//POW)%3
FUN=np.array(list(it.product(range(3),repeat=3))); BANK=np.array([0,26,15,21]) # overwritten by exact lookup below
BANK=np.array([np.flatnonzero(np.all(FUN==v,axis=1))[0] for v in [[0,0,0],[2,2,2],[1,2,0],[2,1,0]]]); FULL=np.arange(27)
ASSIGN=[]
for dev in it.combinations(range(6),3):
 for perm in it.permutations(range(3)):
  act=tuple(i for i in range(6) if i not in dev); d=np.full(6,-1);a=d.copy();d[list(dev)]=perm;a[list(act)]=range(3);ASSIGN.append((d,a))
DEV=np.array([d for d,a in ASSIGN]); ACT=np.array([a for d,a in ASSIGN]); M=len(DEV); IDX=np.arange(M)
PAIRDEV=np.array([np.maximum(DEV[:,i],DEV[:,j]) for i,j in PAIRS]); PAIRACT=np.array([np.maximum(ACT[:,i],ACT[:,j]) for i,j in PAIRS]); VALID=(PAIRDEV>=0)&(PAIRACT>=0); DSAFE=np.maximum(PAIRDEV,0); ASAFE=np.maximum(PAIRACT,0)
# For each pair/state/assignment/function, resulting state or explicit invalid marker.
PRED=np.empty((15,27,M,27),np.int8)
for q in range(15):
 d=DSAFE[q];old=STATES[:,d];p=np.arange(27)[:,None,None]+(FUN[:,old].transpose(1,2,0)-old[:,:,None])*POW[d][None,:,None];PRED[q]=np.where(VALID[q][None,:,None],p,27)

def truth(q,s,m,ops):return int(PRED[q,s,m,ops[ASAFE[q,m]]])
def score(p):return -np.sum(p*np.log(np.maximum(p,1e-300)))
def ratio(pred,y,conf=None):
 p=np.asarray(pred); y=np.asarray(y); r=dict(correct=int((p==y).sum()),total=len(y),predictions=p.tolist())
 if conf is not None:
  c=np.asarray(conf);mask=c>=.9;r.update(confidence=c.tolist(),selected_total=int(mask.sum()),selected_correct=int(((p==y)&mask).sum()))
 return r

class Learner:
 def __init__(self,bank=FULL,prior=None,full=None,eta=.15):
  self.bank=np.asarray(bank); self.w=np.ones(M)/M if prior is None else prior.copy(); self.f=np.full((M,3,len(bank)),1/len(bank)) if full is None else full.copy();self.eta=eta
 def dist(self,q,s):
  w=self.w[:,None]*self.f[IDX,ASAFE[q]]; v=PRED[q,s][:,self.bank];return np.bincount(v.ravel(),weights=w.ravel(),minlength=28)
 def update(self,q,s,y):
  v=PRED[q,s][:,self.bank];ll=self.eta/28+(1-self.eta)*(v==y);old=self.f[IDX,ASAFE[q]];new=old*ll;mass=new.sum(1);ev=float(self.w@mass);self.w*=mass;self.w/=self.w.sum();self.f[IDX,ASAFE[q]]=new/mass[:,None];return ev
 def atomic(self,test,y):
  p=np.array([self.dist(q,s) for q,s in test]);return ratio(p.argmax(1),y,p.max(1))
 def composition(self,seq,y):
  # Sample from the learned joint posterior, not the evaluator or future labels.
  rng=np.random.default_rng(987654);m=rng.choice(M,384,p=self.w/self.w.sum());ops=np.empty((len(m),3),int)
  for a in range(3):
   u=rng.random(len(m));cum=np.cumsum(self.f[m,a],axis=1);ops[:,a]=self.bank[np.minimum((cum<u[:,None]).sum(1),len(self.bank)-1)]
  vals=[];conf=[]
  for row in seq:
   s=np.full(len(m),row[-1]);
   for q in row[:-1]:
    ok=s!=27;s[ok]=PRED[q,s[ok],m[ok],ops[ok,ASAFE[q,m[ok]]]]
   p=np.bincount(s,minlength=28)/len(m);vals.append(int(p.argmax()));conf.append(float(p.max()))
  return ratio(vals,y,conf)

class Independent:
 # Each pair has a separate posterior over 3 devices x 27 local functions, plus invalid.
 def __init__(self,eta):
  self.w=np.full((15,82),1/82);self.eta=eta
 def values(self,s):
  old=STATES[s];return np.r_[(s+(FUN[:,old].T-old[:,None])*POW[:,None]).ravel(),27]
 def dist(self,q,s):return np.bincount(self.values(s),weights=self.w[q],minlength=28)
 def update(self,q,s,y):
  self.w[q]*=self.eta/28+(1-self.eta)*(self.values(s)==y);self.w[q]/=self.w[q].sum()
 def atomic(self,test,y):
  p=np.array([self.dist(q,s) for q,s in test]);return ratio(p.argmax(1),y,p.max(1))
 def composition(self,seq,y):
  pred=[]
  for row in seq:
   s=row[-1]
   for q in row[:-1]:
    if s!=27:s=int(self.dist(q,s).argmax())
   pred.append(s)
  return ratio(pred,y)

def data(seed,scenario,m=None,ops=None,held=None):
 rng=np.random.default_rng(seed);m=int(rng.integers(M)) if m is None else m
 if ops is None:
  ops=rng.choice(BANK,3,replace=False)
  if scenario=='outside':ops[0]=rng.choice(np.setdiff1d(FULL,BANK))
 if held is None:held=set(map(int,rng.choice(15,4,replace=False)))
 pool=[];audit=[];test=[]
 for q in range(15):
  ss=rng.permutation(27)
  if q not in held:pool.extend((q,int(s)) for s in ss[:10]);audit.extend((q,int(s)) for s in ss[10:14])
  test.extend((q,int(s)) for s in ss[14:])
 assert not set(pool)&set(test) and not set(audit)&set(test) and not set(pool)&set(audit)
 clean=np.array([truth(q,s,m,ops) for q,s in pool]);obs=np.tile(clean[:,None],(1,3));eta=.02 if scenario=='clean' else .20
 if scenario=='persistent':
  bad=rng.random(len(pool))<.2;obs[bad]=((clean[bad]+rng.integers(1,28,bad.sum()))%28)[:,None]
 mask=rng.random(obs.shape)<eta;obs=np.where(mask,rng.integers(28,size=obs.shape),obs)
 audit_y=np.array([truth(q,s,m,ops) for q,s in audit]);mask=rng.random(len(audit))<eta;audit_obs=np.where(mask,rng.integers(28,size=len(audit)),audit_y)
 y=np.array([truth(q,s,m,ops) for q,s in test]);seq=[];cy=[];valid=np.flatnonzero(VALID[:,m]);
 for n in (2,3):
  for _ in range(32):
   qs=list(map(int,rng.choice(valid,n,replace=True)));s=int(rng.integers(27));seq.append(qs+[s]);
   for q in qs:s=truth(q,s,m,ops)
   cy.append(s)
 return dict(pool=pool,obs=obs,audit=audit,audit_obs=audit_obs,test=test,y=y,seq=seq,cy=cy,m=m,ops=ops,held=sorted(held),eta=eta)

def fixed_order(x,seed):
 rng=np.random.default_rng(seed);groups={q:list(rng.permutation([i for i,(a,s) in enumerate(x['pool']) if a==q])) for q in range(15)};out=[]
 while any(groups.values()):
  for q in rng.permutation(15):
   if groups[q]:out.append(int(groups[q].pop()))
 return out

def evaluate(l,x):
 a=l.atomic(x['test'],x['y']);c=l.composition(x['seq'],x['cy']);held=[i for i,(q,s) in enumerate(x['test']) if q in x['held']];p=np.array(a['predictions']);a['held_correct']=int((p[held]==x['y'][held]).sum());a['held_total']=len(held)
 # independent audit: source noisy, not oracle. Gate based solely on audit predictive probability.
 probs=np.array([l.dist(q,s)[y] for (q,s),y in zip(x['audit'],x['audit_obs'])]);bad=float(np.mean(probs<.1));a['audit_low_probability_fraction']=bad
 if 'confidence' in a:
  c0=np.array(a['confidence']);gate=(c0>=.9)&(bad<=.35);a['audit_gate_total']=int(gate.sum());a['audit_gate_correct']=int((gate&(p==x['y'])).sum())
 if isinstance(l,Learner):
  m=int(l.w.argmax()); a['assignment_correct']=int(m==x['m']); a['role_correct']=int(((DEV[m]>=0)==(DEV[x['m']]>=0)).sum()); a['role_total']=6
 return dict(atomic=a,composition=c)

CHECK=[4,8,16,32,48]
ARMS=['independent','bank-breadth','flex-breadth','flex-active']
def learn(x,arm,seed):
 l=Independent(.18) if arm=='independent' else Learner(BANK if arm=='bank-breadth' else FULL,eta=.18);order=fixed_order(x,seed);cnt=np.zeros(len(x['pool']),int);history=[];rows=[]
 for n in range(48):
  if arm=='flex-active':
   available=np.flatnonzero(cnt<3); # avoid repeated identical persistent-source evidence, cap to 3
   q=int(max(available,key=lambda i:(score(l.dist(*x['pool'][i]))-.15*cnt[i],-int(i))))
  else:q=order[n]
  a,s=x['pool'][q];y=int(x['obs'][q,cnt[q]]);cnt[q]+=1;l.update(a,s,y);history.append([q,y]);
  if n+1 in CHECK:rows.append(dict(budget=n+1,**evaluate(l,x)))
 return l,dict(history=history,rows=rows)

class Mixture:
 def __init__(self,ls):self.ls=ls;self.w=np.ones(len(ls))/len(ls)
 def dist(self,q,s):return sum(w*l.dist(q,s) for w,l in zip(self.w,self.ls))
 def update(self,q,s,y):
  e=np.array([l.update(q,s,y) for l in self.ls]);self.w*=e;self.w/=self.w.sum()
 atomic=Learner.atomic
 def composition(self,seq,y):
  # Prequential gate chooses MAP model for the composition test (not final labels).
  return self.ls[int(self.w.argmax())].composition(seq,y)

def transfer(old,x,seed):
 # Explicit context is given. Each arm receives identical breadth support stream.
 ls={'reset':Learner(eta=.18),'role-only':Learner(prior=old.w,eta=.18),'reuse-all':Learner(prior=old.w,full=old.f,eta=.18),'gated':Mixture([Learner(eta=.18),Learner(prior=old.w,eta=.18),Learner(prior=old.w,full=old.f,eta=.18)])};order=fixed_order(x,seed);r={k:[] for k in ls};history=[]
 for n in range(33):
  if n in (0,4,8,16,32):
   for k,l in ls.items():
    v=evaluate(l,x);r[k].append(dict(budget=n,**v,gate_weights=l.w.tolist() if k=='gated' else None))
  if n==32:break
  i=order[n];q,s=x['pool'][i];y=int(x['obs'][i,0]);history.append([i,y]);
  for l in ls.values():l.update(q,s,y)
 return r,history

def serial(x):return {k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in x.items()}

def world(seed,scenario,progress=lambda x:None):
 x=data(seed,scenario);r=dict(stage_a=serial(x),arms={});old=None
 for i,k in enumerate(ARMS,1):
  l,v=learn(x,k,seed+110);r['arms'][k]=v
  if k=='flex-breadth':old=l
  progress(i)
 # Related context vs unrelated role mapping are separately specified independent seed regimes.
 rng=np.random.default_rng(seed+190);related=seed%2==0;m=x['m'] if related else int(rng.choice(np.delete(np.arange(M),x['m'])));ops=rng.choice(FULL,3,replace=False)
 z=data(seed+100000,scenario,m=m,ops=ops,held=set(x['held']));r['stage_b']=serial(z);r['related']=related;r['transfer'],r['transfer_history']=transfer(old,z,seed+191);progress(5)
 # Original model is unchanged (copy-on-adapt); report old context after update, not a claim about neural forgetting.
 r['old_after']=evaluate(old,x);progress(6);return r

def validate(r):
 for stage in ('stage_a','stage_b'):
  x=r[stage];p=set(map(tuple,x['pool']));t=set(map(tuple,x['test']));a=set(map(tuple,x['audit']));assert not p&t and not a&t and not a&p
 def rows(v,x):
  for row in v:
   for key,y in [('atomic',x['y']),('composition',x['cy'])]:
    z=row[key];p=np.asarray(z['predictions']);y=np.asarray(y);assert len(p)==len(y)==z['total'] and int(sum(p==y))==z['correct']
    if 'confidence' in z:
     c=np.asarray(z['confidence']);mask=c>=.9;assert int(mask.sum())==z['selected_total'] and int((mask&(p==y)).sum())==z['selected_correct']
   a=row['atomic'];held=[i for i,(q,s) in enumerate(x['test']) if q in x['held']];assert a['held_correct']==sum(np.asarray(a['predictions'])[held]==np.asarray(x['y'])[held])
 for k,v in r['arms'].items():
  x=r['stage_a'];counts={};assert len(v['history'])==48
  for q,y in v['history']:
   n=counts.get(q,0);assert n<3 and y==x['obs'][q][n];counts[q]=n+1
  rows(v['rows'],x)
 for q,y in r['transfer_history']:assert y==r['stage_b']['obs'][q][0]
 for v in r['transfer'].values():rows(v,r['stage_b'])
 rows([r['old_after']],r['stage_a']);assert r['old_after']=={k:v for k,v in r['arms']['flex-breadth']['rows'][-1].items() if k!='budget'}
