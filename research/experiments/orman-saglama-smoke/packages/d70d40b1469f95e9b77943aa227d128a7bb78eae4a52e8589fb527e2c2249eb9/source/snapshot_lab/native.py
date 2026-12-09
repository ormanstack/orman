"""Native-domain learners. Only hypothesis predictions and observed answers are shared.
No common object feature embedding or target labels in policy state."""
import itertools, numpy as np
EPS=1e-9
B=(0,2,4,8,12)
POL=('random','eig','predictive','boundary','surprise','ensemble')
def h(x):
 x=np.clip(x,EPS,1-EPS);return -x*np.log(x)-(1-x)*np.log1p(-x)
def norm(x):
 z=np.exp(x-x.max());return z/z.sum()
def world(seed,domain='strings',condition=0):
 r=np.random.default_rng(seed)
 if domain=='strings':
  alphabet=list(r.permutation(list('abcdef'))); raw=list(itertools.product(alphabet,repeat=3)); raw=[''.join(x) for x in raw]
  rules=[('contains',c) for c in alphabet]+[('first',c) for c in alphabet]+[('last',c) for c in alphabet]+[('equal',i,j) for i,j in [(0,1),(1,2),(0,2)]]+[('repeat',),('distinct',)]
  def ev(x,p):
   k=p[0];return p[1] in x if k=='contains' else x[0]==p[1] if k=='first' else x[-1]==p[1] if k=='last' else x[p[1]]==x[p[2]] if k=='equal' else len(set(x))<3 if k=='repeat' else len(set(x))==3
 elif domain=='interval':
  raw=list(range(-100,101));rules=[('interval',a,b) for a in range(-80,61,20) for b in range(a+20,101,20)]+[('mod',m,k) for m in (3,5,7) for k in range(m)]
  def ev(x,p):return p[1]<=x<p[2] if p[0]=='interval' else x%p[1]==p[2]
 elif domain=='order':
  names=list(r.permutation(list('qrstuvwxyz')));raw=list(itertools.permutations(names,2));rules=[tuple(r.permutation(names)) for _ in range(36)]
  def ev(x,p):return p.index(x[0])<p.index(x[1])
 elif domain=='graph':
  names=list(r.permutation(list('ghijklmn')));raw=list(itertools.permutations(names,2));rules=[]
  for _ in range(40):
   m=np.triu(r.random((len(names),len(names)))<.32,1)
   for k in range(len(names)):m|=m[:,k,None]&m[k,None,:]
   rules.append(m)
  def ev(x,p):return p[names.index(x[0]),names.index(x[1])]
 else:raise ValueError(domain)
 perm=r.permutation(len(raw)); n=min(40,len(raw)//2); nt=min(28,(len(raw)-n)//2); train=[raw[i] for i in perm[:n]];proxy=[raw[i] for i in perm[n:n+nt]];test=[raw[i] for i in perm[n+nt:n+2*nt]]
 def matrix(xs):return np.array([[ev(x,p) for x in xs] for p in rules],float)
 H,P,T=map(matrix,(train,proxy,test));idx=int(r.integers(len(rules)));truth=T[idx].copy();pt=P[idx].copy();yt=H[idx].copy()
 # Hard out-of-bank rules: combination never supplied as a candidate.
 if condition%4==3:
  j=(idx+int(r.integers(1,len(rules))))%len(rules);truth=np.logical_xor(truth,T[j]).astype(float);pt=np.logical_xor(pt,P[j]).astype(float);yt=np.logical_xor(yt,H[j]).astype(float)
 # Irrelevant observations with no predicted relation to targets. 0/50/80% conditions.
 ratio=[0,.5,.8][condition%3];extra=int(n*ratio/(1-ratio));H=np.column_stack((H,np.full((len(rules),extra),.5)));yt=np.r_[yt,r.integers(0,2,extra)];train=train+[f'noise-{i}' for i in range(extra)]
 z=r.permutation(len(train));H=H[:,z];yt=yt[z];train=[train[i] for i in z]
 # Same potential teacher responses for every method and query step.
 acc=np.array([.95]*6+[.70]*7) if condition%2 else np.array([.88]*13)
 noise=r.random((13,len(train)));answers=np.where(noise<acc[:,None],yt[None,:],1-yt[None,:]).astype(int)
 caltruth=r.integers(0,2,24);calanswers=np.where(r.random(24)<acc[0],caltruth,1-caltruth)
 return dict(seed=seed,domain=domain,condition=condition,H=H,P=P,T=T,truth=truth,pt=pt,yt=yt,answers=answers,acc=acc,caltruth=caltruth,calanswers=calanswers,train=train,proxy=proxy,test=test,decoys=extra,rule_count=len(rules))
def run(w,policy,mode='learned',detail=False):
 H,P,T=[w[k] for k in ('H','P','T')];rng=np.random.default_rng(w['seed']+813);log=np.zeros(len(H));available=np.ones(H.shape[1],bool);errors=[];trace=[];curve=[];loss=[];probs=[];states=[];seen=[]
 a0=(4+int((w['caltruth']==w['calanswers']).sum()))/29
 for step in range(13):
  post=norm(log);p=post@T; y=w['truth'];curve.append(float(np.mean((p>=.5)==y)));loss.append(float(-np.mean(y*np.log(np.clip(p,EPS,1))+(1-y)*np.log(np.clip(1-p,EPS,1)))));probs.append(p.tolist())
  if step==12:break
  # recent disagreements are observable, not true teacher accuracy.
  recent=float(np.mean(errors[-4:])) if errors else .1
  a=float(w['acc'][step]) if mode=='oracle' else .8 if mode=='fixed' else float(np.clip(a0-.45*max(0,recent-.22),.55,.97))
  L=H*a+(1-H)*(1-a);m=post@L;t=post@P;joint=(P.T*post)@L;c1=joint/np.clip(m,EPS,1);c0=(t[:,None]-joint)/np.clip(1-m,EPS,1)
  eig=np.maximum(0,h(m)-post@h(L));epig=np.maximum(0,(h(t)[:,None]-m*h(c1)-(1-m)*h(c0)).mean(0));b=1-2*np.abs(post@H-.5);sur=np.zeros(len(m))
  if seen:
   last=seen[-1];sur=(1-np.abs(H[:,last,None]-H).mean(0))*errors[-1]
  f={'eig':eig,'predictive':epig,'boundary':b,'surprise':sur};f['ensemble']=sum(v/(np.ptp(v)+EPS) for v in f.values())/4
  # policy is learned two-branch program: switch by normalized posterior entropy or recent error.
  name=policy
  if isinstance(policy,(list,tuple)) and policy[0]=='blend':
   name='weighted';f[name]=sum(wt*f[k]/(np.ptp(f[k])+EPS) for k,wt in zip(('eig','predictive','boundary','surprise'),policy[1:]))
  elif isinstance(policy,(list,tuple)):
   signal,threshold,lo,hi=policy;v=float(-np.sum(post*np.log(np.clip(post,EPS,1)))/max(1,np.log(len(post)))) if signal=='entropy' else recent;name=hi if v>=threshold else lo
  if name=='random':q=int(rng.choice(np.flatnonzero(available)))
  elif name=='oracle':
   def nll(z):return -(w['pt'][:,None]*np.log(np.clip(z,EPS,1))+(1-w['pt'][:,None])*np.log(np.clip(1-z,EPS,1))).mean(0)
   actual=w['yt']*w['acc'][step]+(1-w['yt'])*(1-w['acc'][step]);score=-(actual*nll(c1)+(1-actual)*nll(c0));q=int(np.argmax(np.where(available,score,-np.inf)))
  else:q=int(np.argmax(np.where(available,f[name],-np.inf)))
  ans=int(w['answers'][step,q]);errors.append(float(abs((post@H)[q]-ans)));seen.append(q);available[q]=False;log+=np.log(np.clip(L[:,q] if ans else 1-L[:,q],EPS,1));trace.append([q,ans,name,a]);states.append(recent)
 out=dict(area=float(np.mean(np.asarray(curve)[list(B)])),acc=[curve[i] for i in B],loss=[loss[i] for i in B],first90=next((i for i,x in enumerate(curve) if x>=.9),None),calibration=24 if mode=='learned' else 0)
 if detail:out.update(trace=trace,probabilities=[probs[i] for i in B],states=states)
 return out
