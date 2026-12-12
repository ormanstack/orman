import numpy as np, math, time, base64, hashlib, io
from ahraz_transformer import initialize,forward,shapes
from tokenizer import restore_tokenizer,CharacterTokenizer
from meta import adam,state,realize
from worlds import rows,balanced

class Text:
 def __init__(self,t):self.t=t;self.mask=t.vocab_size();self.blk=self.mask+1;self.vocab=self.blk+1;self.end=t.end;self.pad=t.pad
 def q(self,q):return [self.t.user]+self.t.encode(q)+[self.t.end,self.t.ahraz]
 def a(self,a):return self.t.encode(a)
 def decode(self,ids):return self.t.decode([i for i in ids if 4<=i<self.mask])

def parent_model(m,seed,kind):
 t=restore_tokenizer(m['tokenizer']) if kind.startswith('short') else CharacterTokenizer();tok=Text(t);c={**m['model_config'],'vocab':tok.vocab,'seed':seed};p=initialize(c);loops=2
 if kind=='short_transfer':
  raw=base64.b64decode(m['checkpoint']['weights']);assert hashlib.sha256(raw).hexdigest()==m['checkpoint']['sha256']
  with np.load(io.BytesIO(raw),allow_pickle=False) as zz:
   for k in p:
    a=zz[k];assert np.isfinite(a).all()
    if k=='E':p[k][:len(a)]=a
    elif k=='O':p[k][:,:a.shape[1]]=a
    elif k=='ob':p[k][:len(a)]=a
    else:assert a.shape==p[k].shape;p[k]=a.copy()
 return p,c,tok,loops

def encode(rs,tok):return [(tok.q(q),tok.a(a),k) for q,a,k in rs]

def canvas(a,L,tok,mode,rng):
 assert len(a)+1<=L
 if mode=='tail':return np.array(a+[tok.end]+[tok.pad]*(L-len(a)-1),np.int32)
 y=np.full(L,tok.blk,np.int32);y[np.sort(rng.choice(L,len(a),replace=False))]=a;return y

def batch(data,ix,tok,mode,L,rng):
 xs=[];ys=[];ms=[]
 for i in ix:
  q,a,_=data[i]
  if mode=='ar':
   s=q+a+[tok.end];xs.append(s[:-1]);ys.append(s[1:]);ms.append([0]*(len(q)-1)+[1]*(len(a)+1))
  else:
   y=canvas(a,L,tok,mode,rng);t=float(rng.uniform(.05,1));m=rng.random(L)<t
   if not m.any():m[int(rng.integers(L))]=True
   x=np.where(m,tok.mask,y);xs.append(q+x.tolist());ys.append([0]*len(q)+y.tolist());ms.append([0]*len(q)+m.astype(int).tolist())
 n=max(map(len,xs));return tuple(np.array([s+[0]*(n-len(s)) for s in z],dtype=np.int32) for z in (xs,ys,ms))
# For fully bidirectional training, equal prompt lengths inside a batch avoids padded input leakage/noise.
def sampler(data,rng,b=8):
 i=int(rng.integers(len(data)));same=[j for j,r in enumerate(data) if len(r[0])==len(data[i][0])];return rng.choice(same,b,replace=len(same)<b)

def loss(p,ba,c,mx,mode,loops):
 x,y,m=ba;z=forward(p,x,c,mx,prefix=mx.full((x.shape[0],),x.shape[1]) if mode!='ar' else None,loops=loops);ce=mx.logsumexp(z,axis=-1)-mx.take_along_axis(z,y[...,None],axis=-1)[...,0];return (ce*m).sum()/mx.maximum(m.sum(),1)

def decode(mx,p,c,tok,q,mode,L,loops,steps=6,rng=None):
 ids=tok.q(q);out=[];calls=0;tle=0;mac=0;score=0.;start=time.monotonic();n=0
 def predict(x,bi):
  nonlocal calls,tle,mac
  calls+=1;tle+=len(x)*c['layers']*loops;mac+=2*len(x)**2*c['dim']*c['layers']*loops
  x=mx.array([x]);return np.array(forward(p,x,c,mx,prefix=mx.full((1,),x.shape[1]) if bi else None,loops=loops))[0].astype(np.float64)
 if mode=='ar':
  for _ in range(L):
   z=predict(ids+out,False)[-1];z[[tok.pad,tok.t.user,tok.t.ahraz,tok.mask,tok.blk]]=-1e9;z-=z.max();prob=np.exp(z);prob/=prob.sum();k=int(prob.argmax()) if rng is None else int(rng.choice(len(prob),p=prob));score+=math.log(max(prob[k],1e-30));n+=1
   if k==tok.end:break
   out.append(k)
 else:
  x=np.full(L,tok.mask,np.int32)
  for s in range(1,steps+1):
   z=predict(ids+x.tolist(),True)[-L:];z[:,[tok.mask,tok.t.user,tok.t.ahraz]]=-1e9
   if mode=='blk':z[:,[tok.end,tok.pad]]=-1e9
   else:z[:,tok.blk]=-1e9
   z-=z.max(-1,keepdims=True);pr=np.exp(z);pr/=pr.sum(-1,keepdims=True);pred=pr.argmax(-1);conf=pr.max(-1);left=np.flatnonzero(x==tok.mask);rem=0 if s==steps else int(L*math.cos(math.pi*s/(2*steps)));chosen=left[np.argsort(-conf[left],kind='stable')[:max(0,len(left)-rem)]];x[chosen]=pred[chosen];score+=float(np.log(np.maximum(conf[chosen],1e-30)).sum());n+=len(chosen)
  assert not (x==tok.mask).any();out=x.tolist()
  if mode=='tail' and tok.end in out:out=out[:out.index(tok.end)]
  out=[k for k in out if k not in (tok.pad,tok.blk,tok.end)]
 return {'text':tok.decode(out),'score':score/max(1,n),'nfe':calls,'tle':tle,'attention_macs':mac,'ms':(time.monotonic()-start)*1000,'tokens':len(out)}

def evaluation(mx,p,c,tok,mode,loops,rs,L,steps=6,bestk=1,records=False):
 rng=np.random.default_rng(8591);out=[];tot={}
 for q,a,k in rs:
  opts=[decode(mx,p,c,tok,q,mode,L,loops,steps,rng if j else None) for j in range(bestk)];g=max(opts,key=lambda o:o['score']);g={**g,**{m:sum(x[m] for x in opts) for m in ('nfe','tle','attention_macs','ms')}};ok=g['text']==a;g.update(q=q,reference=a,kind=k,correct=ok,oracle_candidate=any(x['text']==a for x in opts),length_error=abs(len(g['text'])-len(a)));out.append(g);d=tot.setdefault(k,[0,0]);d[0]+=int(ok);d[1]+=1
 return {'n':len(out),'correct':sum(x['correct'] for x in out),'per_task':tot,'median_ms':float(np.median([x['ms'] for x in out])),'mean_nfe':float(np.mean([x['nfe'] for x in out])),'mean_tle':float(np.mean([x['tle'] for x in out])),'mean_attention_macs':float(np.mean([x['attention_macs'] for x in out])),'mean_char_length_error':float(np.mean([x['length_error'] for x in out])),'records':out if records else []}

def train(mx,m,seed,kind,mode,steps,progress,save_best):
 p,c,tok,loops=parent_model(m,seed,kind);tr=encode(rows('train'),tok);val=balanced(rows('val'),48);L=max(len(a)+1 for _,a,_ in tr);assert L<=32 and max(len(q)+L for q,_,_ in tr)<=c['context'];p={k:mx.array(v) for k,v in p.items()};s=state(p,mx);rng=np.random.default_rng(seed+881);t0=time.monotonic();history=[];best=None;bestkey=(-1,-1e9);beststep=0
 grad=mx.value_and_grad(lambda pp,x,y,mask:loss(pp,(x,y,mask),c,mx,mode,loops),argnums=0)
 for i in range(1,steps+1):
  ba=batch(tr,sampler(tr,rng),tok,mode,L,rng);l,g=grad(p,*[mx.array(v) for v in ba]);p,s=adam(p,g,s,mx,.0005);realize(mx,p,s)
  if i%100==0 or i==steps:
   v=float(l.item());assert np.isfinite(v);progress(i)
  if i%1000==0 or i==steps:
   ev=evaluation(mx,p,c,tok,mode,loops,val,L);key=(ev['correct'],-ev['mean_char_length_error']);history.append({'step':i,'train_loss':float(l.item()),'val':ev})
   if key>bestkey:bestkey=key;beststep=i;best={k:np.array(v) for k,v in p.items()};save_best(best,{'step':i,'val':ev,'config':c,'tokenizer':tok.t.config(),'loops':loops,'L':L})
 return best,{'config':c,'tokenizer':tok.t.config(),'loops':loops,'L':L,'history':history,'beststep':beststep,'seconds':time.monotonic()-t0,'updates':steps,'parameters':sum(v.size for v in best.values()),'val_correct':bestkey[0]}
