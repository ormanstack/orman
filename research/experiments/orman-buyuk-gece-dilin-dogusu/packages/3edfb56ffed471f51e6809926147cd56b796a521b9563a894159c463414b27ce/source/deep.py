"""Additional controlled probes, isolated from production and raw Collect.
Search credit learned on source training only; independent target tasks.
"""
import numpy as np, itertools, math, time, json
from newlabs import rec,acc,rngof,exprval,tree,length

OPS=['+','-','*','/','max','min']
def make_world(seed,kind):
 r=rngof(seed); n=(24,32,40,48)[kind%4]; h=(12,18,24,28)[kind%4]; x=np.arange(n); H=r.integers(0,2,(h,n))
 if kind in (1,5):H=(r.random((h,n))<r.uniform(.1,.4,(h,1))).astype(int)
 if kind in (2,6):H=np.array([(x%int(i%9+2)==(i//9)%(i%9+2)).astype(int) for i in range(h)])
 if kind in (3,7):
  a=r.integers(0,2,(h,n//2));H=np.concatenate([a, a[:,r.permutation(n//2)]],axis=1)
 y=H[int(r.integers(h))];q=r.uniform(.55,.99,n);cost=r.integers(1,5,n)
 if kind>=4: q=r.uniform(.51,.85,n);cost=r.integers(1,7,n)
 return H,y,q,cost,r.random(n)
def play(w,e):
 H,y,q,cost,noise=w;p=np.ones(len(H))/len(H);b=16;used=[]
 while b>0:
  v=p@H;u=4*v*(1-v);x=np.stack([u,2*q-1,1/cost,np.full(len(y),len(used)/16)])
  scores=u*(2*q-1)**2/cost if e is None else np.broadcast_to(exprval(e,x),(len(y),)).copy()
  scores=np.where(cost<=b,scores,-np.inf);scores[used]=-np.inf;i=int(np.argmax(scores))
  if not np.isfinite(scores[i]):break
  used.append(i);b-=int(cost[i]);a=y[i] if noise[i]<q[i] else 1-y[i];p*=np.where(H[:,i]==a,q[i],1-q[i]);p/=p.sum()
 return acc((p@H>=.5).astype(int),y)
def mutate(r,e,op):
 if op==0:return tree(r,4)
 if op==1:return [str(r.choice(OPS)),e,tree(r,2)] if length(e)<23 else tree(r,4)
 if op==2:
  if isinstance(e,int):return int(r.integers(4))
  return [str(r.choice(OPS)),e[1],e[2]]
 if op==3:
  if isinstance(e,int):return tree(r,3)
  return e[int(r.integers(1,3))]
 if isinstance(e,int):return tree(r,3)
 return [e[0],tree(r,2),e[2]] if r.random()<.5 else [e[0],e[1],tree(r,2)]
def source_search(seed, count, dev_n, target=False, guide=None, tick=None, stop=None):
 # Each independent replicate learns its own expressions from new worlds. No test-driven selection.
 base=seed*100000; kinds=(4,5,6,7) if target else (0,1,2,3)
 train=[make_world(base+i,kinds[i%4]) for i in range(dev_n)]
 validation=[make_world(base+10000+i,kinds[i%4]) for i in range(48)]
 testk=(0,1,2,3) if target else (4,5,6,7)
 test=[make_world(base+20000+i,testk[i%4]) for i in range(64)]
 def fit(e,worlds):return float(np.mean([play(w,e) for w in worlds]))-.001*length(e)
 arms=['random','evolved'] if guide is None else ['unguided','guided'];banks={a:[] for a in arms};seen={a:set() for a in arms};rng={a:rngof(seed+i*81) for i,a in enumerate(arms)};credit=np.ones((5,2));snap=[];done=0;cost={a:0 for a in arms};t=time.monotonic()
 # Fixed equal number of candidates and world evaluations per arm. Dedup by syntax.
 for j in range(count):
  if stop and stop():break
  for name in arms:
   rr=rng[name];bank=banks[name];parent=None;op=0
   for attempt in range(64):
    if not bank or name=='random':e=tree(rr,5)
    else:
     parent=bank[int(rr.integers(min(12,len(bank))))];weights=np.asarray(guide,float) if name=='guided' else np.ones(5);op=int(rr.choice(5,p=weights/weights.sum()));e=mutate(rr,parent[1],op)
    if length(e)>47:continue
    key=json.dumps(e,separators=(',',':'))
    if key not in seen[name]:break
   else:
    # Bounded attempt. Duplicate evaluation is charged; never stall.
    e=tree(rr,4);key=json.dumps(e,separators=(',',':'))
   seen[name].add(key);score=fit(e,train);cost[name]+=len(train)
   if name=='evolved' and parent is not None:credit[op,1]+=1;credit[op,0]+=int(score>parent[0])
   bank.append((score,e));bank.sort(key=lambda z:z[0],reverse=True);del bank[24:]
  done=j+1
  if done in (64,256,1024,4096,16384,count):snap.append({'candidates':done,'train_best':{k:float(v[0][0]) for k,v in banks.items()}})
  if tick and done%32==0:tick(done,count)
 if not done:return None
 picked={k:max(v,key=lambda z:fit(z[1],validation))[1] for k,v in banks.items()}
 scores={k:float(np.mean([play(w,e) for w in test])) for k,e in picked.items()};scores['hand']=float(np.mean([play(w,None) for w in test]));score_by_kind={k:{str(kind):float(np.mean([play(test[i],e) for i in range(len(test)) if testk[i%4]==kind])) for kind in testk} for k,e in {**picked,'hand':None}.items()}
 return rec(seed,scores,candidates=done,unique={k:len(v) for k,v in seen.items()},world_evaluations=cost,expression=picked,credit=credit.tolist(),snapshots=snap,by_kind=score_by_kind,elapsed=time.monotonic()-t,train_worlds=dev_n,guide=guide,target=target,limitation='A Bayesian posterior and supplied uncertainty/reliability/cost features remain. Searches new arithmetic scoring expressions, not unrestricted invention of learning laws.')

def causal_stress(seed):
 r=rngof(seed);n=6;X=np.array(list(itertools.product([0,1],repeat=n)));H=np.unique(np.array([X[:,i] if op==0 else X[:,i]&X[:,j] if op==1 else X[:,i]^X[:,j] for i in range(n) for j in range(n) if i!=j for op in range(3)]),axis=0);target=H[int(r.integers(len(H)))];reg=seed%6
 # Passive observations deliberately select one confounded context, independent test combinations.
 passive=np.flatnonzero(X[:,4]==X[:,0]);obs=r.choice(passive,6,replace=False);init=np.prod(np.where(H[:,obs]==target[obs],.96,.04),axis=1);init/=init.sum();teacher=(.60,.85,.98,.75,.95,.65)[reg];actcost=(1,3,9,2,6,1)[reg];available=np.arange(len(X)) if reg in (2,4) else passive; actids=np.arange(len(X)) if reg!=5 else np.flatnonzero(X[:,3]==0);noise=r.random((2,len(X)));out={};counts={}
 for arm in ('adaptive','ask','act','mix','random','passive'):
  p=init.copy();b=18;used=set();hist=[]
  while b and arm!='passive':
   v=p@H;choices=[]
   for ch,ids,q,c in ((0,available,teacher,1),(1,actids,.98,actcost)):
    if c>b or (arm=='ask' and ch) or (arm=='act' and not ch):continue
    for i in ids:
     if (ch,int(i)) in used:continue
     val=4*v[i]*(1-v[i])*(2*q-1)**2/c
     if arm=='random':val=float(r.random())
     if arm=='mix':val+=float(ch==len(hist)%2)
     choices.append((val,ch,int(i),q,c))
   if not choices:break
   _,ch,i,q,c=max(choices);used.add((ch,i));b-=c;a=target[i] if noise[ch,i]<q else 1-target[i];p*=np.where(H[:,i]==a,q,1-q);p/=p.sum();hist.append(ch)
  out[arm]=acc((p@H>=.5).astype(int),target);counts[arm]={'ask':hist.count(0),'act':hist.count(1),'spent':18-b}
 return rec(seed,out,regime=reg,channels=counts)

def perspective(seed):
 r=rngof(seed);n=320;reg=seed%4;s=r.integers(0,3,n);actor=r.integers(0,3,n);receiver=r.integers(0,3,n);pos=r.integers(0,12,(n,3));goal=r.integers(0,12,n);rows=np.arange(n);delta=abs(goal-pos[rows,s]);y=np.where(actor==s,0,np.where(receiver==s,1,2)) if reg<2 else (delta<=2).astype(int) if reg==2 else (goal%2).astype(int)
 # Labels anonymous permuted; speaker 2 never in training. Compare learned models on same data.
 tr=np.flatnonzero(s!=2)[:144];te=np.flatnonzero(s==2);va=np.flatnonzero(s!=2)[144:];raw=np.column_stack([s,actor,receiver,pos,goal]);rel=np.column_stack([actor==s,receiver==s,delta,goal]);both=np.column_stack([raw,rel]);
 def pred(x):
  x=x.astype(float);scale=np.maximum(x[tr].std(0),.25);dd=((x[:,None,:]-x[tr][None,:,:])/scale)**2;idx=np.argsort(dd.sum(2),axis=1)[:,:5];return np.array([np.bincount(y[tr[v]],minlength=3).argmax() for v in idx])
 a,b,c=map(pred,(raw,rel,both));best=max((a,b,c),key=lambda p:acc(p[va],y[va]));return rec(seed,{'selected':acc(best[te],y[te]),'absolute':acc(a[te],y[te]),'relative':acc(b[te],y[te]),'combined':acc(c[te],y[te])},regime=reg,n_test=len(te),limitation='Relative operators provided as candidates, not independently invented; no natural Turkish labels.')

def source_truth(seed):
 r=rngof(seed);reg=seed%4;n=260;y=r.integers(0,2,n);sp=r.integers(0,5,n);m=r.integers(0,2,n);rel=np.array([.95,.80,.65,.55,.8]);q=np.clip(rel[sp]+(m==0)*(.08 if reg!=2 else -.08)-(m==1)*(.12 if reg!=2 else -.05),.51,.99);claim=np.where(r.random(n)<q,y,1-y);tr=np.arange(160);te=np.arange(160,n)
 def est(i,kind):
  ix=tr if kind=='global' else tr[sp[tr]==sp[i]] if kind=='speaker' else tr[(sp[tr]==sp[i])&(m[tr]==m[i])];return (2+np.sum(claim[ix]==y[ix]))/(4+len(ix))
 scores={};changes={};brier={}
 # Independent direct check is strong, repeated pressure copies the same claim, not independent observations.
 for arm in ('provenance','repeat','speaker','global'):
  prob=[];correct=[]
  for i in te:
   truth=float(y[i]);a=int(claim[i]);p=est(i,'speaker' if arm=='speaker' else 'global' if arm=='global' else 'joint')
   # Fixed per-item check shared across arms using a derived seed.
   evidence=int(y[i] if rngof(seed*1000+int(i)).random()<.94 else 1-y[i]);l=(1 if a else -1)*math.log(p/(1-p));l*=5 if arm=='repeat' else 1;l+=(1 if evidence else -1)*math.log(.94/.06);v=1/(1+math.exp(-l));prob.append(v);correct.append(int(v>=.5)==truth)
  scores[arm]=float(np.mean(correct));brier[arm]=float(np.mean((np.array(prob)-y[te])**2))
 return rec(seed,scores,regime=reg,brier=brier,limitation='Simulated report source and evidence tags given; no claim about Turkish evidential morphemes.')

def relation_sleep(seed):
 r=rngof(seed);n=24;reg=seed%4;types=4;table=r.integers(-1,types,(types,types));counts=np.ones((types,types,types+1));sample_n=(2,4,8,16)[reg]
 for a,b in itertools.product(range(types),repeat=2):
  for j in range(sample_n):c=int(table[a,b] if r.random()>.15 else r.integers(-1,types));counts[a,b,c+1]+=1
 learned=np.argmax(counts,2)-1;confidence=counts.max(2)/counts.sum(2);# completely new chains; no target answer is available to learner
 test=r.integers(0,types,(200,3));
 def solve(t,tab,cut=0):
  a,b,c=map(int,t);d=int(tab[a,b]);return -1 if d<0 or confidence[a,b]<cut or confidence[d,c]<cut else int(tab[d,c])
 truth=np.array([solve(t,table) for t in test]);direct=np.array([learned[a,b] for a,b,c in test]);online=np.array([solve(t,learned) for t in test]);macro={t:solve(t,learned,.45) for t in itertools.product(range(types),repeat=3)};cached=np.array([macro[tuple(t)] for t in test]);return rec(seed,{'offline':acc(cached,truth),'online':acc(online,truth),'direct':acc(direct,truth),'abstain':acc(np.full(len(truth),-1),truth)},regime=reg,coverage=float(np.mean(cached>=0)),false_assert=float(np.mean((cached>=0)&(cached!=truth))),cached_entries=len(macro),offline_ops=2*len(macro),query_ops=2*len(test),limitation='Composition table learned from noisy examples, chain composition structure supplied. -1 includes no conclusion and abstention.')

def lifetime_stress(seed):
 r=rngof(seed);reg=seed%4;N=(12,24,48,96)[reg];bank=r.integers(0,2,(N,8));memory={k:[] for k in ('fifo','selective','all','reset')};cur=[];retention={k:[] for k in memory};ops={k:0 for k in memory};past=[]
 for t in range(100):
  fam=int(r.integers(N));target=bank[fam].copy()
  if t%9==8:target[int(r.integers(8))]^=1;bank[fam]=target.copy()
  order=r.permutation(8);ob=order[:3];test=order[3:];rr={}
  for name,m in memory.items():
   candidates=[(i,v) for i,v in enumerate(m) if np.all(v['value'][ob]==target[ob])];ops[name]+=3*len(m);p=np.mean([v['value'] for i,v in candidates],0)>=.5 if candidates else np.full(8,target[ob].mean()>=.5);rr[name]=acc(p[test],target[test]);
   for i,v in candidates:v['hits']+=1
   if name!='reset':
    m.append({'value':target.copy(),'hits':0,'born':t});
    if name!='all' and len(m)>24:
     i=0 if name=='fifo' else min(range(len(m)),key=lambda j:(m[j]['hits']+.05*(m[j]['born']-t),m[j]['born']));m.pop(i)
  if t<20:past.append(target.copy())
  if t%10==9:
   for name,m in memory.items():retention[name].append(float(np.mean([any(np.array_equal(x,v['value']) for v in m) for x in past])))
  cur.append(rr)
 return rec(seed,{k:float(np.mean([x[k] for x in cur])) for k in memory},regime=reg,early={k:float(np.mean([x[k] for x in cur[:20]])) for k in memory},late={k:float(np.mean([x[k] for x in cur[-20:]])) for k in memory},retention=retention,ops=ops,limitation='Full post-task feedback and aligned binary inputs supplied. Retention is exact archived table presence, not general comprehension.')
