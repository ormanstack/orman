import numpy as np, time
from worlds import episode

def init(seed):
 r=np.random.default_rng(seed);return {'w':(r.normal(size=(8,64))*.2).astype('float32'),'b':np.zeros(64,np.float32),'v':(r.normal(size=(64,2))*.1).astype('float32'),'c':np.zeros(2,np.float32)}
def logits(p,x,mx):return mx.tanh(x@p['w']+p['b'])@p['v']+p['c']
def loss(p,x,y,mx):
 z=logits(p,x,mx);return mx.mean(mx.logsumexp(z,axis=-1)-mx.take_along_axis(z,y[:,None],axis=-1)[:,0])
def arr(ep,mx):return tuple(mx.array(x) for x in ep)
def adam(p,g,s,mx,lr=.001):
 m,v,t=s;t+=1;m={k:.9*m[k]+.1*g[k] for k in p};v={k:.999*v[k]+.001*g[k]**2 for k in p};p={k:p[k]*(1-lr*.01)-lr*m[k]/(1-.9**t)/(mx.sqrt(v[k]/(1-.999**t))+1e-8) for k in p};return p,(m,v,t)
def state(p,mx):return ({k:mx.zeros_like(v) for k,v in p.items()},{k:mx.zeros_like(v) for k,v in p.items()},0)
def realize(mx,p,s):mx.eval(p,s[0],s[1])
def alpha(p,mode,mx):return {k:mx.full(v.shape if mode=='param' else (),.05) for k,v in p.items()}
def adapt(p,a,x,y,mx,fo=True,steps=5,mode='sgd'):
 t=p;out=[t];s=state(t,mx)
 for _ in range(steps):
  g=mx.grad(lambda q:loss(q,x,y,mx))(t)
  if mode=='adam':t,s=adam(t,g,s,mx,.01)
  else:t={k:t[k]-a[k]*(mx.stop_gradient(g[k]) if fo else g[k]) for k in t}
  out.append(t)
 return out

def fit(mx,seed,mode,steps,progress,parent=None):
 rng=np.random.default_rng(seed+299);p={k:mx.array(v) for k,v in (init(seed) if parent is None else parent).items()}
 a=alpha(p,'param' if 'param' in mode else 'layer',mx);sp=state(p,mx);sa=state(a,mx);t0=time.monotonic();hist=[]
 families=['linear','threshold','xor'];fo='full' not in mode;fixed=mode in ('fo_init','full_init');frozen=mode.startswith('std_') and mode!='std_train';isstd=mode=='std_train'
 for i in range(1,steps+1):
  sx,sy,qx,qy,_,_=arr(episode(rng,families[(i-1)%3]),mx)
  if isstd:
   l,g=mx.value_and_grad(lambda q:loss(q,mx.concatenate([sx,qx]),mx.concatenate([sy,qy]),mx))(p);p,sp=adam(p,g,sp,mx);realize(mx,p,sp)
  else:
   def outer(th,al):
    tr=adapt(th,al,sx,sy,mx,fo);return sum(loss(tr[j],qx,qy,mx) for j in (1,3,5))/3
   if fixed:l,g=mx.value_and_grad(lambda q:outer(q,a))(p);p,sp=adam(p,g,sp,mx);realize(mx,p,sp)
   elif frozen:l,g=mx.value_and_grad(lambda al:outer(p,al))(a);a,sa=adam(a,g,sa,mx,.0005);a={k:mx.clip(v,-.3,.3) for k,v in a.items()};realize(mx,a,sa)
   else:
    l,g=mx.value_and_grad(outer,argnums=(0,1))(p,a);p,sp=adam(p,g[0],sp,mx);a,sa=adam(a,g[1],sa,mx,.0005);a={k:mx.clip(v,-.3,.3) for k,v in a.items()};realize(mx,p,sp);realize(mx,a,sa)
  if i%100==0 or i==steps:
   v=float(l.item());assert np.isfinite(v);hist.append([i,v]);progress(i)
 return {k:np.array(v) for k,v in p.items()},{k:np.array(v) for k,v in a.items()},{'history':hist,'seconds':time.monotonic()-t0,'outer_steps':steps,'inner_updates':0 if isstd else steps*5,'full_second_order':not fo,'parameter_count':sum(v.size for v in p.values()),'alpha_count':0 if isstd or fixed else sum(v.size for v in a.values())}

def evaluate(mx,p,a,seed,split,mode='sgd',n=12):
 p={k:mx.array(v) for k,v in p.items()};a={k:mx.array(v) for k,v in a.items()};rng=np.random.default_rng(seed+({'val':98700,'final':178900}[split]));out={};t0=time.monotonic()
 for fam in ('linear','xor','gate','radial'):
  for shots in (1,2,4,8):
   acc={str(k):0 for k in (0,1,3,5,10)};den=0;revision=[]
   for _ in range(n):
    sx,sy,qx,qy,oldx,oldy=arr(episode(rng,fam),mx);tr=adapt(p,a,sx[:shots],sy[:shots],mx,True,10,mode)
    for k in (0,1,3,5,10):acc[str(k)]+=int(np.sum(np.array(logits(tr[k],qx,mx)).argmax(-1)==np.array(qy)))
    den+=len(qy)
    # Separate explicit correction: reverse a subset of support labels; unrelated original examples remain unchanged.
    p1=tr[3];rev=adapt(p1,a,sx[:shots],1-sy[:shots],mx,True,3,mode)[3];pr=np.array(logits(rev,sx[:shots],mx)).argmax(-1);base=np.array(logits(p1,oldx,mx)).argmax(-1);after=np.array(logits(rev,oldx,mx)).argmax(-1);revision.append([float(np.mean(pr==1-np.array(sy[:shots]))),float(np.mean(after==np.array(oldy))),float(np.mean(base==np.array(oldy)))])
   out[f'{fam}_{shots}']={'n':den,'correct':acc,'revision_correct_old_after_old_before':np.mean(revision,axis=0).tolist()}
 return {'curves':out,'seconds':time.monotonic()-t0,'scope':'vector rule families, not Turkish text; gate/radial held out from meta training'}
