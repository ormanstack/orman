"""Independent character-ngram critic, learned on train negatives only."""
import numpy as np,hashlib,time
from meta import adam,state,realize
from worlds import rows,balanced
D=512

def vec(q,a):
 v=np.zeros(D,np.float32)
 # Separate signed hashed ngrams; lexical overlap is explicit but no gold answer features.
 for j,s in enumerate((q.casefold(),a.casefold(),q.casefold()+'|'+a.casefold())):
  for n in (1,2,3):
   for i in range(len(s)-n+1):
    h=int.from_bytes(hashlib.blake2b((str(j)+s[i:i+n]).encode(),digest_size=4).digest(),'little');v[h%D]+=1 if (h>>31)==0 else -1
 return v/max(1.,float(np.linalg.norm(v)))
def examples(rs,seed):
 rng=np.random.default_rng(seed);xs=[];ys=[];pool={k:list(dict.fromkeys(a for _,a,t in rs if k==t)) for k in set(r[2] for r in rs)}
 for q,a,k in rs:
  xs.append(vec(q,a));ys.append(1);neg=[x for x in pool[k] if x!=a]
  if neg:xs.append(vec(q,neg[int(rng.integers(len(neg)))]));ys.append(0)
  if a[::-1]!=a:xs.append(vec(q,a[::-1]));ys.append(0)
  xs.append(vec(q,''));ys.append(0)
 return np.array(xs),np.array(ys,np.int32)
def score(p,x,mx):return mx.tanh(x@p['w']+p['b'])@p['v']+p['c']
def fit(mx,seed,steps,progress):
 r=np.random.default_rng(seed);p={'w':mx.array(r.normal(0,.04,(D,64)).astype('float32')),'b':mx.zeros(64),'v':mx.array(r.normal(0,.05,(64,2)).astype('float32')),'c':mx.zeros(2)};s=state(p,mx);x,y=examples(rows('train'),seed);t0=time.monotonic();history=[]
 for i in range(1,steps+1):
  ix=r.choice(len(x),32);a=mx.array(x[ix]);b=mx.array(y[ix]);
  def loss(pp):
   z=score(pp,a,mx);return (mx.logsumexp(z,axis=-1)-mx.take_along_axis(z,b[:,None],axis=-1)[:,0]).mean()
  l,g=mx.value_and_grad(loss)(p);p,s=adam(p,g,s,mx,.001);realize(mx,p,s)
  if i%100==0 or i==steps:history.append([i,float(l.item())]);progress(i)
 return {k:np.array(v) for k,v in p.items()},{'history':history,'seconds':time.monotonic()-t0,'updates':steps,'parameters':sum(v.size for v in p.values())}
def evaluate(mx,p,rs):
 x,y=examples(rs,9101);z=np.array(score({k:mx.array(v) for k,v in p.items()},mx.array(x),mx));pr=z.argmax(-1);return {'correct':int(sum(pr==y)),'n':len(y),'false_accept':int(sum((pr==1)&(y==0))),'negative_n':int(sum(y==0)),'false_reject':int(sum((pr==0)&(y==1))),'positive_n':int(sum(y==1))}
def select(mx,p,gen,c,tok,mode,loops,rs,L,steps=6):
 from generation import decode
 r=np.random.default_rng(177);p={k:mx.array(v) for k,v in p.items()};out=[]
 for q,a,kind in rs:
  options=[decode(mx,gen,c,tok,q,mode,L,loops,steps,r if i else None) for i in range(6 if mode=='ar' else 1)];z=np.array(score(p,mx.array(np.array([vec(q,x['text']) for x in options])),mx));margin=z[:,1]-z[:,0];u=max(range(len(options)),key=lambda j:options[j]['score']);v=int(margin.argmax());out.append({'q':q,'reference':a,'kind':kind,'speaker':options[u]['text'],'listener':options[v]['text'],'speaker_score':options[u]['score'],'listener_score':float(margin[v]),'has_correct':any(x['text']==a for x in options),'speaker_correct':options[u]['text']==a,'listener_correct':options[v]['text']==a,'candidate_n':len(options)})
 res={}
 for which in ('speaker','listener'):
  ordered=sorted(out,key=lambda o:-o[which+'_score']);risk=[1-sum(x[which+'_correct'] for x in ordered[:i])/i for i in range(1,len(ordered)+1)];res[which]={'aurc':float(np.mean(risk)),'acc_at_coverage':{str(c):1-risk[max(1,int(len(ordered)*c))-1] for c in (.8,.9,1.)}}
 return {'summary':res,'records':out,'n':len(out),'oracle_candidates':sum(x['has_correct'] for x in out),'note':'exact-match proxy; shared-backbone listener and answerability test deferred; deterministic diffusion single candidate'}
