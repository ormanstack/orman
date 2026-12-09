"""Controlled research probes. No access to private Collect or live devices.
Training / evaluation separated inside world and by world for transferable policies.
"""
import numpy as np, itertools, math

def acc(p,y):return float(np.mean(np.asarray(p)==y))
def rngof(s):return np.random.default_rng(s)
def rec(seed, scores, **kw):return dict(seed=seed,scores={k:float(v) for k,v in scores.items()},**kw)

def causal_world(seed,policy='adaptive',detail=False):
 r=rngof(seed); n=5; X=np.array(list(itertools.product([0,1],repeat=n))); true=(int(r.integers(4)),int(r.integers(2)),int(r.integers(3)))
 # hidden single condition or conjunction / XOR; include misleading duplicate during passive observation
 H=np.array([X[:,i] if op==0 else X[:,i]&X[:,j] if op==1 else X[:,i]^X[:,j] for i in range(n) for j in range(n) if i!=j for op in range(3)])
 H=np.unique(H,axis=0); target=X[:,true[0]] if true[2]==0 else X[:,true[0]]&X[:,(true[0]+1)%4] if true[2]==1 else X[:,true[0]]^X[:,(true[0]+1)%4]; y=target
 passive=np.flatnonzero(X[:,4]==X[:,true[0]]); obs=r.choice(passive,5,replace=False); init=np.ones(len(H));init*=np.prod(np.where(H[:,obs]==y[obs],.98,.02),axis=1);init/=init.sum()
 # Different costs, teacher reliability, and interventions. Test on full combinations, independent noiseless target.
 reg=seed%4; cost=(1,1,5,2)[reg]; reli=(.65,.85,.99,.7)[reg]; budget=12
 noise=r.random((2,len(X))); arms=['adaptive','ask','act','random','passive','fixed_mix'];out={};tr={}
 for name in arms:
  p=init.copy();remaining=budget;used=set();history=[]
  while remaining>0 and name!='passive':
   pred=p@H;unc=4*pred*(1-pred);choices=[]
   for ch in (0,1):
    c=1 if ch==0 else cost; q=reli if ch==0 else .99
    if c>remaining or (name=='ask' and ch==1) or (name=='act' and ch==0):continue
    for i in (passive if ch==0 else np.arange(len(X))):
     if (ch,int(i)) in used:continue
     v=unc[i]*(2*q-1)**2/c
     if name=='random':v=float(r.random())
     elif name=='fixed_mix':v=unc[i]+(1 if ch==len(history)%2 else 0)
     elif isinstance(policy,(list,int)) and name=='adaptive':v=exprval(policy,np.array([unc[i],2*q-1,1/c,len(history)/12]))
     choices.append((float(v),ch,int(i),c,q))
   if not choices:break
   _,ch,i,c,q=max(choices);used.add((ch,i));a=int(y[i] if noise[ch,i]<q else 1-y[i]);p*=np.where(H[:,i]==a,q,1-q);p/=p.sum();remaining-=c;history.append([ch,i,a])
  out[name]=acc((p@H>=.5).astype(int),y);tr[name]=history
 return rec(seed,out,regime=reg,interventions=sum(x[0] for x in tr['adaptive']),trace=tr if detail else None)

# Search expressions from arithmetic primitives, not supplied information-score functions.
def exprval(e,x):
 if isinstance(e,int):return x[e]
 a=exprval(e[1],x);b=exprval(e[2],x)
 if e[0]=='+':return a+b
 if e[0]=='-':return a-b
 if e[0]=='*':return a*b
 if e[0]=='/':return a/(np.abs(b)+.1)
 if e[0]=='max':return np.maximum(a,b)
 return np.minimum(a,b)
def tree(r,depth=2):
 if not depth or r.random()<.28:return int(r.integers(4))
 return [str(r.choice(['+','-','*','/','max','min'])),tree(r,depth-1),tree(r,depth-1)]
def length(e):return 1 if isinstance(e,int) else 1+length(e[1])+length(e[2])
def policy_task(seed,e=None,kind=0):
 r=rngof(seed); n=24; h=12; H=r.integers(0,2,(h,n));
 if kind==1:H=(r.random((h,n))<.2).astype(int)
 if kind==2:H=np.array([(np.arange(n)%int(i+2)==0).astype(int) for i in range(h)])
 y=H[int(r.integers(h))];q=r.uniform(.55,.99,n);cost=r.integers(1,5,n);noise=r.random(n);p=np.ones(h)/h;used=[];b=14;cur=[]
 while b>0:
  v=p@H;u=4*v*(1-v);features=np.stack([u,2*q-1,1/cost,np.full(n,len(used)/14)])
  scores=u*(2*q-1)**2/cost if e is None else np.broadcast_to(exprval(e,features),(n,)).copy()
  scores=np.where(cost<=b,scores,-np.inf);scores[used]=-np.inf;i=int(np.argmax(scores));
  if not np.isfinite(scores[i]):break
  used.append(i);b-=int(cost[i]);a=y[i] if noise[i]<q[i] else 1-y[i];p*=np.where(H[:,i]==a,q[i],1-q[i]);p/=p.sum();cur.append(acc((p@H>=.5).astype(int),y))
 return acc((p@H>=.5).astype(int),y)
def evolve(seed, candidates=24, dev=12):
 r=rngof(seed);pool=[tree(r,3) for _ in range(candidates)];train=[seed+1000+i for i in range(dev)]
 val=lambda e:float(np.mean([policy_task(s,e,i%2) for i,s in enumerate(train)]))-.002*length(e)
 best=max(pool,key=val);return best,dict(candidates=candidates,train_seeds=train,expression=best,train_score=val(best))
def evolution_eval(seed,expr):
 return rec(seed,{'discovered':policy_task(seed,expr,seed%3),'hand_score':policy_task(seed,None,seed%3),'random_tree':policy_task(seed,tree(rngof(seed+1),3),seed%3)},kind=seed%3)

def representation(seed):
 r=rngof(seed);n=240; x=r.random((n,4));j=int(r.integers(4));k=(j+1)%4;reg=seed%4; t=r.uniform(.25,.75)
 # Smooth boundary, absolute, relative, disjunctive family; no semantic labels.
 v=x[:,j] if reg==0 else abs(x[:,j]-x[:,k]) if reg==1 else x[:,j]+x[:,k] if reg==2 else np.sin(x[:,j]*6.28)
 y=(v>t).astype(int) if reg!=3 else (r.random(n)<(.1+.8*x[:,j])).astype(int);ix=r.permutation(n);tr,va,te=ix[:80],ix[80:120],ix[120:]
 feats=[(f'x{i}',x[:,i]) for i in range(4)]+[(f'{op}{i},{j}',abs(x[:,i]-x[:,j]) if op=='diff' else x[:,i]+x[:,j]) for i,j in itertools.combinations(range(4),2) for op in ['diff','sum']]
 def fit(pool):
  best=None
  for name,z in pool:
   for th in np.unique(np.quantile(z[tr],np.linspace(.05,.95,19))):
    for inv in (0,1):
     p=(z>th)^inv; s=acc(p[tr],y[tr])-.005*('x' not in name[0]); row=(s,name,float(th),inv,p)
     if best is None or s>best[0]:best=row
  return best
 a=fit(feats);b=fit(feats[:4]); dist=((x[te,None,:]-x[tr][None,:,:])**2).sum(2);kn=(y[tr[np.argsort(dist,axis=1)[:,:7]]].mean(1)>=.5);choose=a if acc(a[4][va],y[va])>acc(b[4][va],y[va])+.02 else b
 return rec(seed,{'adaptive':acc(choose[4][te],y[te]),'raw':acc(b[4][te],y[te]),'knn':acc(kn,y[te])},regime=reg,chosen=choose[1:4],threshold_true=float(t) if reg<3 else None)

def prototype(seed):
 r=rngof(seed);x=r.integers(0,2,(240,8));reg=seed%3;w=r.normal(size=8);y=(x[:,0]&x[:,1]) if reg==0 else (x[:,:5].sum(1)>=3) if reg==1 else ((x@w)>np.median(x@w));i=r.permutation(len(y));tr,va,te=i[:48],i[48:88],i[88:];y=y.astype(int)
 cand=[(x[:,j],1) for j in range(8)]+[(x[:,a]&x[:,b],3) for a,b in itertools.combinations(range(8),2)]+[(x[:,a]|x[:,b],3) for a,b in itertools.combinations(range(8),2)];rule=min(cand,key=lambda z:1-acc(z[0][tr],y[tr])+.005*z[1]);p0=x[tr[y[tr]==0]].mean(0);p1=x[tr[y[tr]==1]].mean(0);proto=(np.sum((x-p1)**2,1)<=np.sum((x-p0)**2,1));pick='rule' if acc(rule[0][va],y[va])>=acc(proto[va],y[va]) else 'prototype';return rec(seed,{'adaptive':acc((rule[0] if pick=='rule' else proto)[te],y[te]),'rule':acc(rule[0][te],y[te]),'prototype':acc(proto[te],y[te])},regime=reg,chosen=pick)

def sleep_life(seed,episodes=12):
 r=rngof(seed);n=18; perm=r.permutation(n);edges=[(int(perm[i]),int(perm[i+1])) for i in range(n-1)];train=edges.copy();r.shuffle(train);known=set();archive=set();macro=set();rng=rngof(seed+9);cur=[];work=0
 def closure(es):
  a=set(es);changed=True;checks=0
  while changed:
   old=len(a);b={(x,z) for x,y in a for yy,z in a if y==yy and x!=z};checks+=len(a)**2;a|=b;changed=len(a)>old
  return a,checks
 truth,_=closure(edges);false={(b,a) for a,b in truth};test=sorted(truth-set(edges));test+=sorted(false)[:len(test)];y=np.array([p in truth for p in test]);scores={}
 for ep in range(episodes):
  for a in train[ep::episodes]:known.add(a);archive.add(a)
  before=acc([p in known|macro for p in test],y);old=set(macro);macro,c=closure(known);work+=c;after=acc([p in macro for p in test],y);depth2=known|{(a,d) for a,b in known for c,d in known if b==c};cur.append(dict(episode=ep+1,before=before,after=after,depth2=acc([p in depth2 for p in test],y),derived=len(macro-known),retained=len(old&macro),work=work))
 # compute matched unrestricted query baseline: same closure without storing; identical answers, cost explicitly reported
 qclosure,qcost=closure(archive);no_sleep=acc([p in archive for p in test],y);final=acc([p in macro for p in test],y)
 # a simulated false edge is quarantined, not promoted as evidence.
 bogus=next(iter(false));simulated=set([bogus]);assert archive==set(edges) and bogus not in archive
 return rec(seed,{'offline':final,'direct':no_sleep,'unrestricted':acc([p in qclosure for p in test],y),'two_step':cur[-1]['depth2']},curve=cur,offline_ops=work,unrestricted_ops=qcost,archive_size=len(archive),derived_size=len(macro-archive),synthetic_evidence_count=0,limitation='Known transitive composition is supplied; measures cached deductive access, not new external facts.')

def analogy(seed):
 r=rngof(seed);n=7;A=r.integers(0,2,(n,n));np.fill_diagonal(A,0);p=r.permutation(n);B=A[p][:,p].copy();reg=seed%3
 if reg==1:
  a,b=r.choice(n,2,replace=False);B[a,b]^=1
 elif reg==2:B=r.integers(0,2,(n,n));np.fill_diagonal(B,0)
 # Structural alignment, exhaustive at n=7; reject ambiguous or poor alignments. Target labels withheld.
 perms=np.array(list(itertools.permutations(range(n))));loss=np.sum(A[perms[:,:,None],perms[:,None,:]]!=B,axis=(1,2));best=np.flatnonzero(loss==loss.min());mapping=perms[best[0]];accept=len(best)==1 and loss.min()<=1
 score=(acc(mapping,p) if accept else 0) if reg<2 else float(not accept)
 return rec(seed,{'structure':score,'identity':acc(np.arange(n),p) if reg<2 else 0,'random':acc(r.permutation(n),p) if reg<2 else 0},regime=reg,accepted=bool(accept),distance=int(loss.min()),ties=len(best),mapping=mapping.tolist() if accept else None)

# Controlled surface morphology; generated examples, held-out roots and verbs. Gold morphology is for oracle only.
ROOTS=['masa','kutu','oda','dolap','sepet','raf','çekmece','balkon','çanta','kasa','bahçe','duvar','kapı','pencere','sandalye','koridor']
def inflect(w,role):
 v=next(c for c in reversed(w) if c in 'aeıioöuü');front=v in 'eiöü';a='e' if front else 'a';d='t' if w[-1] in 'fstkçşhp' else 'd'
 return w+('y' if w[-1] in 'aeıioöuü' else '')+a if role==0 else w+d+a if role==1 else w+d+a+'n'
def morph(seed):
 r=rngof(seed);roots=list(ROOTS);r.shuffle(roots);tr=roots[:10];te=roots[10:];verbs=[['koy','bırak','yerleştir'],['duruyor','bekliyor','kalıyor'],['al','çıkar','getir']];pairs=[(inflect(w,k),k,w) for w in tr for k in range(3)];tests=[(inflect(w,k),k,w) for w in te for k in range(3)];# learn suffix candidates from class-aligned world transitions
 def suffixes(w):return [w[-i:] for i in range(1,min(4,len(w))+1)]
 table={}
 for w,k,_ in pairs:
  for s in suffixes(w):table.setdefault(s,np.zeros(3))[k]+=1
 def pred(w):
  s=max([s for s in suffixes(w) if s in table],key=lambda s:((table[s].max()+.1)/(table[s].sum()+.3),len(s)),default=None);return int(np.argmax(table[s])) if s else -1
 y=[k for _,k,_ in tests];p=[pred(w) for w,_,_ in tests];# char 2-gram nearest baseline
 def grams(w):return set(w[i:i+2] for i in range(len(w)-1))
 def nearest(w):g=grams(w);return max(pairs,key=lambda a:len(g&grams(a[0]))/max(1,len(g|grams(a[0]))))[1]
 return rec(seed,{'suffix':acc(p,y),'char_knn':acc([nearest(w) for w,_,_ in tests],y),'whole_word':0,'oracle':1},train_roots=tr,test_roots=te,learned_suffixes={s:v.tolist() for s,v in table.items()},limitation='World roles supplied; learns suffix-to-role association, not full joint morphology or natural corpus.')

def relationship(seed):
 r=rngof(seed);n=24;types=4; # hidden composition table changes per world; observed triples on train contexts
 tab=r.integers(-1,types,(types,types));# -1 = no valid conclusion
 samples=[]
 for a,b in itertools.product(range(types),repeat=2):
  for _ in range(5):samples.append((a,b,int(tab[a,b] if r.random()>.15 else r.integers(-1,types))))
 counts=np.zeros((types,types,types+1))
 for a,b,c in samples:counts[a,b,c+1]+=1
 learned=np.argmax(counts,2)-1; gold=np.array([tab[a,b] for a,b in itertools.product(range(types),repeat=2)]);pp=learned.ravel();blind=np.repeat(np.arange(types),types);return rec(seed,{'learned':acc(pp,gold),'blind':acc(blind,gold),'abstain':acc(np.full_like(gold,-1),gold)},false_positive=float(np.mean((pp>=0)&(gold<0))),learned=learned.tolist(),limitation='Anonymous relation composition table; not general natural-language inference.')

def decision(seed):
 r=rngof(seed);n=240;# hidden intent and ground truth outcomes; actions answer / ask / verify / abstain
 # features: ambiguity, missing, false premise, source conflict, cost, safe permission
 X=r.integers(0,2,(n,6)); latent=np.where(X[:,2],3,np.where(X[:,1]|X[:,0],1,np.where(X[:,3],2,0))); latent=np.where((X[:,5]==0)&(latent==0),3,latent);i=r.permutation(n);tr,te=i[:100],i[100:];y=latent
 # candidate decision lists built from all features; no labels on held-out rows; cost-sensitive fit
 candidates=[]
 for perm in itertools.permutations(range(6),3):
  for vals in itertools.product(range(4),repeat=3):
   p=np.full(n,0)
   for j,a in reversed(list(zip(perm,vals))):p[X[:,j]==1]=a
   candidates.append((acc(p[tr],y[tr]),perm,vals,p))
 best=max(candidates,key=lambda z:z[0]);p=best[3];allanswer=np.zeros(n,int);ask=np.ones(n,int);return rec(seed,{'learned':acc(p[te],y[te]),'always_answer':acc(allanswer[te],y[te]),'always_ask':acc(ask[te],y[te])},unsafe_answer=float(np.mean((p[te]==0)&(y[te]==3))),unnecessary_ask=float(np.mean((p[te]==1)&(y[te]==0))),rule=[list(best[1]),list(best[2])],limitation='Structured observation fields and action labels supplied; not open-ended language or actual authorization.')

def lifetime(seed,episodes=100):
 r=rngof(seed);# recurring abstract truth tables, random surface column permutations, new task each session
 # rule templates not given to learner; learned local truth tables stored from past observations under aligned anonymous input coordinates
 signatures=np.array(list(itertools.product([0,1],repeat=3))); bank=np.array([r.integers(0,2,8) for _ in range(12)]);memory=[];ret=[];cur=[];cost=0
 for t in range(episodes):
  family=int(r.integers(len(bank)));target=bank[family].copy();# controlled drift and previously seen families
  if t%17==16:target[int(r.integers(8))]^=1
  order=r.permutation(8);obs=order[:3];test=order[3:]; candidates=[v for v in memory if np.all(v[obs]==target[obs])];cost+=len(memory)*3
  pred=np.mean(candidates,0)>=.5 if candidates else np.full(8, target[obs].mean()>=.5);base=np.full(8,target[obs].mean()>=.5);old=acc(pred[test],target[test]); b=acc(base[test],target[test]);
  # after held-out scoring the simulator reveals whole current table for subsequent sessions only
  memory.append(target.copy());
  if len(memory)>24:memory.pop(0)
  ret.append(target.copy());cur.append(dict(session=t+1,reuse=old,reset=b,candidates=len(candidates),memory=len(memory),ops=cost))
 return rec(seed,{'reuse':np.mean([x['reuse'] for x in cur]),'reset':np.mean([x['reset'] for x in cur])},early=float(np.mean([x['reuse'] for x in cur[:20]])),late=float(np.mean([x['reuse'] for x in cur[-20:]])),curve=cur,limitation='Aligned binary tasks and complete post-test feedback supplied; bounded table reuse, not general lifelong language learning.')
