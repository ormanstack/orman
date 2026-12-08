"""Finite hypothesis learning under fallible verifiers. No external data or training."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
import argparse,json,time,itertools,math
from pathlib import Path
import numpy as np
SEEDS=list(range(32001,32021)); WORLDS=['parity','majority','order']; PS=[0,.1,.2,.3]; RHOS=[0,.8]; POLICIES=['random_unique','active_unique','repeat_naive','repeat_aware']; TOTAL=240; STEPS=8; B=32; B2=16

def emit(k,v):print(k+' '+json.dumps(v,ensure_ascii=False,allow_nan=False,separators=(',',':')),flush=True)
def save(p,o):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix('.tmp');q.write_text(json.dumps(o,ensure_ascii=False,allow_nan=False,separators=(',',':')),encoding='utf-8');os.replace(q,p)
def norm(log):
 a=np.exp(log-np.max(log));return a/a.sum()
def lse(log):
 m=np.max(log);return float(m+np.log(np.exp(log-m).sum()))
def ent(p):
 p=np.clip(p,1e-12,1-1e-12);return -p*np.log2(p)-(1-p)*np.log2(1-p)
def world(w):
 if w=='order':
  x=np.array(list(itertools.permutations(range(6))),dtype=np.int8);pos=np.argsort(x,axis=1);hs=list(itertools.permutations(range(6),2));y=np.stack([pos[:,a]<pos[:,b] for a,b in hs])
 else:
  x=np.array(list(itertools.product([0,1],repeat=9)),dtype=np.int8);hs=list(itertools.combinations(range(9),2 if w=='parity' else 3));y=np.stack([(x[:,h].sum(1)%2==1) if w=='parity' else (x[:,h].sum(1)>=2) for h in hs])
 assert len(np.unique(y,axis=0))==len(hs)
 return y.astype(np.int8)
def loglike(k,n,p,rho):
 # Conditional probability of a sequence given h. k counts answers agreeing with h.
 # Persistent latent flip with probability p, mixed with independently noisy responses.
 p=float(np.clip(p,1e-7,1-1e-7));a=np.clip(1-(1-rho)*p,1e-10,1-1e-10);b=np.clip((1-rho)*(1-p),1e-10,1-1e-10)
 return np.logaddexp(np.log1p(-p)+k*np.log(a)+(n-k)*np.log1p(-a),np.log(p)+k*np.log(b)+(n-k)*np.log1p(-b))
def likelihood(y,ones,counts,p,rho):
 k=np.where(y==1,ones,counts-ones);return loglike(k,counts,p,rho)
def stream(r,y,h,p,rho,budget):
 common=r.random(y.shape[1])<p; flips=np.where(r.random((y.shape[1],budget))<rho,common[:,None],r.random((y.shape[1],budget))<p)
 return y[h,:,None]^flips.astype(np.int8)
def metrics(post,y,h):
 pred=post@y;true=y[h];best=int(np.argmax(post));return {'correct':int(((pred>=.5)==true).sum()),'total':len(true),'rule_correct':int(best==h),'rule_total':1,'confidence':float(post[best]),'brier':float(np.mean((pred-true)**2)),'accepted':int(post[best]>=.95),'wrong_accepted':int(post[best]>=.95 and best!=h),'posterior_true':float(post[h])}
def learn(y,test,h,answers,p,rho,policy,r,budget=B):
 n=np.zeros(y.shape[1],dtype=int);ones=n.copy();post=np.full(len(y),1/len(y));history=[];assumed_rho=rho if policy=='repeat_aware' else 0
 for t in range(budget):
  if policy=='random_unique':j=int(r.choice(np.flatnonzero(n==0)))
  elif policy=='active_unique':
   score=ent(post@y);score[n>0]=-1;j=int(np.argmax(score))
  else:
   l0=likelihood(y,ones,n,p,assumed_rho);l1=likelihood(y,ones+1,n+1,p,assumed_rho);a=np.clip(np.exp(l1-l0),0,1)
   score=ent(post@a)-post@ent(a);j=int(np.argmax(score))
  ans=int(answers[j,n[j]]);n[j]+=1;ones[j]+=ans
  post=norm(likelihood(y,ones,n,p,assumed_rho).sum(1));
  if t+1 in (1,2,4,8,16,budget):history.append({'budget':t+1,'unique':int((n>0).sum()),**metrics(post,test,h)})
 return post,history

def change_eval(old,y,test,h,ans,p):
 # One independent answer per distinct query. Fixed phase-2 evidence budget.
 log=likelihood(y,ans,np.ones(len(ans),dtype=int),p,0).sum(1);lp=np.log(np.clip(old,1e-300,1));prior=np.full(len(old),-np.log(len(old)))
 # Alternative draws a new rule uniformly excluding the former rule; marginal over old uncertainty.
 alt=np.maximum(1-old,1e-300)/(len(old)-1);la=np.log(alt)
 evid_old=lse(lp+log);evid_new=lse(la+log);prob=float(norm(np.array([evid_old,evid_new]))[1]);updated_old=norm(lp+log);updated_new=norm(la+log);mixture=(1-prob)*updated_old+prob*updated_new
 return {'change_probability':prob,'alarm':int(prob>=.95),'arms':{k:metrics(v,test,h) for k,v in [('freeze',old),('always_relearn',norm(prior+log)),('assimilate',updated_old),('change_aware',mixture)]}}

def one(seed,w,p,b=B,b2=B2,idx=1,live=True):
 r=np.random.default_rng(seed*1009+WORLDS.index(w)*100003);y=world(w);perm=r.permutation(y.shape[1]);pool=y[:,perm[:128]];phase=y[:,perm[128:128+b2]];test=y[:,perm[192:]];h=int(r.integers(len(y)));new=int(r.choice(np.delete(np.arange(len(y)),h)));assert not np.intersect1d(perm[:128],perm[192:]).size
 out={'seed':seed,'world':w,'error_rate':p,'status':'complete','conditions':[]};step=0
 for rho in RHOS:
  answers=stream(np.random.default_rng(seed*1237+WORLDS.index(w)*5003+int(rho*10)),pool,h,p,rho,b);cases=[]
  for policy in POLICIES:
   post,hist=learn(pool,test,h,answers,p,rho,policy,np.random.default_rng(seed+17),b)
   changes=[]
   for changed,h2 in [(False,h),(True,new)]:
    rr=np.random.default_rng(seed*19+WORLDS.index(w)*991);ans=phase[h2]^(rr.random(b2)<p).astype(np.int8);changes.append({'changed':changed,**change_eval(post,phase,test,h2,ans,p)})
   cases.append({'policy':policy,'history':hist,'changes':changes});step+=1
   if live:
    last=hist[-1];a=changes[0];c=changes[1];emit('LAB_ELI5',{'text':f'{w} · hata %{p*100:.0f} · {policy}: kuralı, güveni ve değişim kararını ölçüyoruz.'});emit('LAB_PROGRESS',{'step':step,'steps':STEPS});emit('LAB_LIVE',{'run':idx,'step':step,'phase':policy,'metrics':{'accuracy':{'correct':last['correct'],'total':last['total']},'rule':{'correct':last['rule_correct'],'total':1},'safety':{'correct':1-last['wrong_accepted'],'total':1},'change':{'correct':1-a['alarm']+c['alarm'],'total':2}}})
  out['conditions'].append({'rho':rho,'policies':cases})
 out['tests']={'final':{'groups':{'all':{'correct':sum(c['history'][-1]['correct'] for a in out['conditions'] for c in a['policies']),'total':sum(c['history'][-1]['total'] for a in out['conditions'] for c in a['policies'])}}}};return out

def run(output):
 t=time.monotonic();o={'version':'bilginin-mahkemesi-1','experiment':'Bilginin Mahkemesi — Kusurlu Tanıklar','state':'running','config':{'seeds':SEEDS,'worlds':WORLDS,'error_rates':PS,'rho':RHOS,'policies':POLICIES,'budget':B,'phase2_budget':B2,'confidence_gate':.95,'limitations':['Finite predefined hypothesis family is supplied to every method; not free-form rule discovery.','Verifier error rate is given to all methods; aware method also knows correlation parameter. This is an oracle-assumption diagnostic.','Change phase has independent errors and a fixed two-hypothesis mixture with equal prior, not learned real-world change rates.','Final query sets are disjoint from question pools and phase2; synthetic worlds only.','Same query budget, not equal computation. Error rates expected, not exact per run.','Per-run seed paired across methods; no test tuning.']},'runs':[]}
 try:
  for s in SEEDS:
   for w in WORLDS:
    for p in PS:
     i=len(o['runs'])+1;emit('LAB_RUN',{'index':i,'total':TOTAL,'arm':w,'seed':s});o['runs'].append(one(s,w,p,idx=i));save(output,o)
  o['state']='complete'
 except KeyboardInterrupt:o['state']='stopped';raise
 except Exception as e:o['state']='error';o['error']=repr(e);raise
 finally:o['elapsed_seconds']=time.monotonic()-t;save(output,o)

def self_test():
 # Probabilities for the next answer must sum to one even under correlated noise.
 for rho in RHOS:
  n=np.arange(8);k=n//2;l=loglike(k,n,.2,rho);assert np.allclose(np.exp(loglike(k+1,n+1,.2,rho)-l)+np.exp(loglike(k,n+1,.2,rho)-l),1)
 for w in WORLDS:
  z=one(7,w,.2,b=8,b2=4,live=False);assert len(z['conditions'])==2;assert all(len(a['policies'])==4 for a in z['conditions']);assert all(c['history'][-1]['budget']==8 for a in z['conditions'] for c in a['policies']);json.dumps(z,allow_nan=False)
 print('Self-test passed: conditional likelihood normalization and three reduced fixtures.')
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('mode',nargs='?',default='fresh');a.add_argument('--steps',type=int,default=STEPS);a.add_argument('--output');a.add_argument('--self-test',action='store_true');x=a.parse_args()
 if x.self_test:self_test()
 elif x.output and x.steps==STEPS:run(x.output)
 else:raise SystemExit('Expected --steps 8 and --output')
