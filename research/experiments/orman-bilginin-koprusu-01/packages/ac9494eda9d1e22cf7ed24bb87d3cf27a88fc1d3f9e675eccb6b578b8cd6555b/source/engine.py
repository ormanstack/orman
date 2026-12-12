"""Functional training and deterministic evaluation. All optimization states are explicit."""
import math, hashlib, io, base64, json
import numpy as np
from ahraz_transformer import forward,initialize
from mechanisms import encode_pairs,logprob
from tokenizer import BPETokenizer,CharacterTokenizer

def freeze(p):return {k:np.array(v).copy() for k,v in p.items()}
def digest(p):
 h=hashlib.sha256()
 for k,v in sorted(p.items()):h.update(k.encode());h.update(np.asarray(v).tobytes())
 return h.hexdigest()
def checkpoint(p):
 b=io.BytesIO();np.savez_compressed(b,**freeze(p));raw=b.getvalue();return {'weights':base64.b64encode(raw).decode(),'sha256':hashlib.sha256(raw).hexdigest()}
def cfg(t,seed,dim=48):return dict(vocab=t.vocab_size(),dim=dim,context=192,heads=4,layers=2,seed=seed)
def fit(rows,cap=895):return BPETokenizer.fit([s for r in rows for s in r[:2]],max(0,cap-CharacterTokenizer().vocab_size()),2)
class DropView:
 def __init__(self,t,r):self.t=t;self.r=r
 def __getattr__(self,k):return getattr(self.t,k)
 def encode(self,s):
  x=list(s)
  for a,b in self.t.merges:
   o=[];i=0
   while i<len(x):
    if i+1<len(x) and x[i]==a and x[i+1]==b and self.r.random()>=.15:o.append(a+b);i+=2
    else:o.append(x[i]);i+=1
   x=o
  return [self.t.ids[k] for k in x]
def extend(old,rows,cap=895,add=110):
 from collections import Counter
 import re
 seq=Counter(w for r in rows for s in r[:2] for w in re.findall(r'\S+',s));ss=[([old.tokens[i] for i in old.encode(w)],n) for w,n in sorted(seq.items())];merges=list(old.merges);seen=set(old.tokens)
 for _ in range(min(add,max(0,cap-old.vocab_size()))):
  cnt=Counter()
  for s,n in ss:
   for a,b in zip(s,s[1:]):
    if a+b not in seen:cnt[a,b]+=n
  if not cnt:break
  a,b=min(cnt,key=lambda q:(-cnt[q],q))
  if cnt[a,b]<2:break
  merges.append([a,b]);seen.add(a+b);ss=[(old.apply(s,a,b),n) for s,n in ss]
 return BPETokenizer(merges)

def pack(rows,tok):
 pairs=[tuple(r[:2]) for r in rows];x,y,a,u,n=encode_pairs(pairs,tok)
 # User loss excludes role markers, includes user end. Prefix never includes first answer token.
 u=u*(~np.isin(y,[0,1,2]));assert x.shape[1]<=192,(x.shape,'context overflow')
 return x,y,a,u,n

def batch(arr,ix):
 x,y,a,u,n=[v[ix] for v in arr];w=int(np.max(np.sum(x!=0,axis=1)));return x[:,:w],y[:,:w],a[:,:w],u[:,:w],n

def inputs(xp,arr):return tuple(xp.array(v) for v in arr)
def default_arm(**k):return {'prefix':False,'loops':1,'weight':.5,'hinge':0.,'margin':.25,**k}
def objective(p,arr,c,xp,arm,wrong=None):
 x,y,a,u,n=arr;pr=n if arm['prefix'] else None
 z=forward(p,x,c,xp,prefix=pr,loops=arm['loops']);lp=logprob(z,y,xp)
 # Prefix user loss only from a separate causal pass, no leaked targets.
 ulp=logprob(forward(p,x,c,xp,loops=arm['loops']),y,xp) if arm['prefix'] and arm['weight'] else lp
 loss=-((lp*a).sum()+arm['weight']*(ulp*u).sum())/(a.sum()+arm['weight']*u.sum())
 if 'catW' in p:loss=loss+0.*(p['catW'].sum()+p['catb'].sum())
 if arm['hinge'] and wrong is not None:
  xx,yy,aa,uu,nn=wrong;ll=logprob(forward(p,xx,c,xp,prefix=nn if arm['prefix'] else None,loops=arm['loops']),yy,xp)
  m=a*(y!=3);mm=aa*(yy!=3);gap=(lp*m).sum(-1)/m.sum(-1)-(ll*mm).sum(-1)/mm.sum(-1)
  loss=loss+arm['hinge']*xp.maximum(0,arm['margin']-gap).mean()
 return loss

def state(p,xp):return ({k:xp.zeros_like(v) for k,v in p.items()},{k:xp.zeros_like(v) for k,v in p.items()},0)
def adam(p,g,s,lr,wd,xp):
 m,v,t=s;t+=1;m={k:.9*m[k]+.1*g[k] for k in p};v={k:.999*v[k]+.001*g[k]*g[k] for k in p};q={k:p[k]*(1-lr*wd)-lr*(m[k]/(1-.9**t))/(xp.sqrt(v[k]/(1-.999**t))+1e-8) for k in p}
 return q,(m,v,t)
def realize(xp,p,s=None):
 if xp is not np:xp.eval(p) if s is None else xp.eval(p,s[0],s[1])
def grad(xp,p,arr,c,arm,wrong=None):
 l,g=xp.value_and_grad(lambda pp:objective(pp,arr,c,xp,arm,wrong))(p);xp.eval(l,g);return l,g

def pcgrad(g,h,xp):
 common=list(g);dot=sum((g[k]*h[k]).sum() for k in common);norm=sum((g[k]*g[k]).sum() for k in common)+1e-12;coef=xp.minimum(dot/norm,0);return {k:h[k]-coef*g[k] for k in common},dot

def bpc(p,c,tok,rows,xp,arm,early=0,return_rows=False):
 arr=pack(rows,tok);vals=[];tot=den=0.;acc=0;nn=0;lens=np.array([0 if i<4 else len(t) for i,t in enumerate(tok.tokens)])
 for i in range(0,len(rows),8):
  ix=np.arange(i,min(i+8,len(rows)));x,y,a,u,n=batch(arr,ix);z=forward(p,xp.array(x),c,xp,prefix=xp.array(n) if arm['prefix'] else None,loops=arm['loops']);lp=np.asarray(logprob(z,xp.array(y),xp),dtype=np.float64);m=a*(y!=3)
  if early:m=m*(np.cumsum(m,axis=1)<=early)
  cnt=(lens[y]*m).sum(1);num=-(lp*m).sum(1)/math.log(2);vals.extend((num/np.maximum(cnt,1)).tolist());tot+=float(num.sum());den+=float(cnt.sum());acc+=int(((np.array(z).argmax(-1)==y)*m).sum());nn+=int(m.sum())
 return {'bpc':tot/den,'teacher_token_accuracy':acc/max(1,nn),'per_row':vals if return_rows else [],'chars':int(den)}

def pairs_only(rows):return [tuple(r[:2]) for r in rows]
def rank(p,c,tok,rows,xp,arm,early=0):
 # Deduplicate answer texts; conditional log likelihood per character.
 distinct=[];seen=set()
 for q,a in pairs_only(rows):
  k=a.casefold().strip()
  if k not in seen:distinct.append((q,a));seen.add(k)
 n=len(distinct)
 if n<2:return {'pool':n,'top1':None,'top3':None}
 rs=[(q,a) for q,_ in distinct for _,a in distinct];v=bpc(p,c,tok,rs,xp,arm,early,True)['per_row'];m=-np.array(v).reshape(n,n);cen=m-m.mean(0);r=[1+int(np.sum(np.delete(cen[i],i)>=cen[i,i]-1e-10)) for i in range(n)]
 return {'pool':n,'top1':sum(i==1 for i in r),'top3':sum(i<=3 for i in r),'ranks':r,'early_tokens':early}
def generate(p,c,tok,q,xp,arm,oracle='',limit=36,memory=None):
 ids=[tok.user]+tok.encode(q)+[tok.end,tok.ahraz];n=len(ids);out=tok.encode(oracle);ids+=out
 for _ in range(limit):
  if len(ids)>=c['context']:break
  z,h=forward(p,xp.array([ids]),c,xp,prefix=xp.array([n]) if arm['prefix'] else None,loops=arm['loops'],hidden=True);z=np.asarray(z)[0,-1].astype(float);z[:3]=-np.inf
  if memory is None:k=int(z.argmax())
  else:
   keys,targets,lam=memory;pr=knn_mix(z,np.asarray(h)[0,-1],keys,targets,lam);pr[:3]=0;k=int(pr.argmax())
  if k==tok.end:return {'text':tok.decode(out),'ended':True}
  out.append(k);ids.append(k)
 return {'text':tok.decode(out),'ended':False}
def exact(p,c,tok,rows,xp,arm,cap=None):
 rows=rows[:cap] if cap else rows;got=[generate(p,c,tok,q,xp,arm,limit=min(24,len(tok.encode(a))+4)) for q,a in pairs_only(rows)];return {'n':len(rows),'correct':sum(g['ended'] and g['text']==a for g,(_,a) in zip(got,pairs_only(rows))),'records':[{**g,'q':q,'reference':a} for g,(q,a) in zip(got,pairs_only(rows))]}
def audit(p,c,t,rows,xp,arm,full=False):
 real=bpc(p,c,t,rows,xp,arm);sh=[bpc(p,c,t,[(rows[(i+j)%len(rows)][0],r[1]) for i,r in enumerate(rows)],xp,arm)['bpc'] for j in (1,3,7)];empty=bpc(p,c,t,[('',r[1]) for r in rows],xp,arm)['bpc'];out={'real':real,'shuffled':sh,'empty':empty,'delta_context':float(np.mean(sh)-real['bpc'])}
 if full:
  out['rank']=rank(p,c,t,rows,xp,arm);out['early_rank']=rank(p,c,t,rows,xp,arm,6);out['generation']=[{'q':q,'reference':a,'free':generate(p,c,t,q,xp,arm),'oracle_2':generate(p,c,t,q,xp,arm,t.decode(t.encode(a)[:2]))} for q,a in pairs_only(rows)[:12]]
 return out

def memory(p,c,t,rows,xp,arm):
 ar=pack(rows,t);ks=[];ys=[]
 for i in range(0,len(rows),8):
  x,y,a,u,n=batch(ar,np.arange(i,min(i+8,len(rows))));_,h=forward(p,xp.array(x),c,xp,prefix=xp.array(n) if arm['prefix'] else None,loops=arm['loops'],hidden=True);ks.append(np.array(h)[a.astype(bool)]);ys.append(y[a.astype(bool)])
 k=np.concatenate(ks).astype(np.float32);k/=np.maximum(np.linalg.norm(k,axis=1,keepdims=True),1e-12);return k,np.concatenate(ys)
def knn_mix(z,h,k,y,lam):
 pr=np.exp(z-z.max());pr/=pr.sum();sim=k@(h/ max(float(np.linalg.norm(h)),1e-12));ix=np.argpartition(-sim,min(16,len(sim))-1)[:min(16,len(sim))];w=np.exp((sim[ix]-sim[ix].max())/.1);w/=w.sum();return (1-lam)*pr+lam*np.bincount(y[ix],weights=w,minlength=len(pr))
def knn_eval(p,c,t,rows,xp,arm,k,ys):
 arr=pack(rows,t);acc={str(l):0. for l in (0.,.15,.3,.5)};den=sum(len(r[1]) for r in rows)
 for i in range(0,len(rows),8):
  x,y,a,u,n=batch(arr,np.arange(i,min(i+8,len(rows))));z,h=forward(p,xp.array(x),c,xp,prefix=xp.array(n) if arm['prefix'] else None,loops=arm['loops'],hidden=True);m=(a>0)&(y!=3)
  for zz,hh,yy in zip(np.array(z)[m],np.array(h)[m],y[m]):
   for l in (0.,.15,.3,.5):acc[str(l)]-=math.log(max(float(knn_mix(zz.astype(float),hh,k,ys,l)[yy]),1e-30))/math.log(2)/den
 return acc

def draw(rng,n,b=4):return rng.choice(n,b,replace=n<b)

def weak_negative(rows,i):
 q,a=rows[i][:2];aw=set(a.lower().split());qw=set(q.lower().split());opts=[]
 if len(rows[i])>2 and rows[i][2]=='role':
  stem=q.split(' Eylem')[0];opp=next((r[0] for r in rows if r[0].split(' Eylem')[0]==stem and r[1]!=a),None)
  if opp:return opp,a
 for j,r in enumerate(rows):
  if j==i or r[1].lower()==a.lower() or r[0].lower()==q.lower():continue
  w=set(r[0].lower().split());score=len(qw&w)/max(1,len(qw|w));opts.append((score,j))
 return (rows[min(opts)[1]][0],a) if opts else (q,a)

def frozen_probe(p,c,t,train,val,xp,arm):
 # Probe only on controlled explicit actor/object labels, fit exclusively on train.
 def features(rows):
  ar=pack(rows,t);h=[];e=[]
  for i in range(0,len(rows),8):
   x,y,a,u,n=batch(ar,np.arange(i,min(i+8,len(rows))));_,hh=forward(p,xp.array(x),c,xp,prefix=xp.array(n) if arm['prefix'] else None,loops=arm['loops'],hidden=True);h.append(np.asarray(hh)[np.arange(len(x)),n-1]);emb=np.asarray(p['E'])[x];e.append(np.stack([emb[j,:int(nn)].mean(0) for j,nn in enumerate(n)]))
  return np.concatenate(h),np.concatenate(e)
 cls=sorted(set(r[1] for r in train));y=np.eye(len(cls))[[cls.index(r[1]) for r in train]];ft=features(train);fv=features(val);res={}
 for name,x,z in zip(('last_hidden','mean_embedding'),ft,fv):
  x=np.concatenate([x,np.ones((len(x),1))],axis=1);z=np.concatenate([z,np.ones((len(z),1))],axis=1);w=np.linalg.solve(x.T@x+np.eye(x.shape[1])*.1,x.T@y);pr=(z@w).argmax(1);res[name]={'correct':sum(cls[j]==r[1] for j,r in zip(pr,val)),'n':len(val),'classes':len(cls)}
 return res
