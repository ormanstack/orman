"""Mechanistic memory benchmark: equal 1024 float store, abstract keys, not Brain."""
import numpy as np,time
from meta import adam,state,realize
D=32;SLOTS=16
r=np.random.default_rng(12341);WVIEW=np.linalg.qr(r.normal(size=(D,D)))[0].astype('float32');QVIEW=np.linalg.qr(r.normal(size=(D,D)))[0].astype('float32')
def dataset(rng,n):
 key=rng.normal(size=(n,D)).astype('float32');key/=np.linalg.norm(key,axis=1,keepdims=True);y=rng.integers(4,size=n,dtype=np.int32);ix=rng.choice(n,max(1,n//4),replace=False);z=y.copy();z[ix]=(z[ix]+rng.integers(1,4,len(ix)))%4;write=np.concatenate([key,key[ix]]);labels=np.concatenate([y,z[ix]]);return write,labels,key,z,y,ix

def initial(seed):
 rng=np.random.default_rng(seed);return {'kw':(np.eye(D)+rng.normal(0,.05,(D,D))).astype('float32'),'kq':(np.eye(D)+rng.normal(0,.05,(D,D))).astype('float32'),'gate':np.zeros(D,np.float32),'decay':np.array(3.,np.float32),'alpha':np.ones((D,D),np.float32),'u':rng.normal(0,.15,(D+4,48)).astype('float32'),'v':rng.normal(0,.15,(48,4)).astype('float32')}
def norm(x,mx):return x/mx.sqrt(mx.sum(x*x,axis=-1,keepdims=True)+1e-8)
def read(p,write,labels,query,mode,address,mx):
 w=norm(write@mx.array(WVIEW)@p['kw'],mx) if address=='learned' else write;q=norm(query@mx.array(QVIEW)@p['kq'],mx) if address=='learned' else query;v=(labels[:,None]==mx.arange(D)[None,:]).astype(mx.float32)
 if mode=='kv':
  # FIFO, recency bias and learned addressing. No extra uncounted stored float array beyond key/value.
  ww=w[-SLOTS:];vv=v[-SLOTS:];s=q@ww.T*20+mx.arange(len(ww))[None,:]*.04;s=s-s.max(axis=-1,keepdims=True);a=mx.exp(s);out=(a/a.sum(axis=-1,keepdims=True))@vv
 else:
  h=mx.zeros((D,D));dec=.9+.1/(1+mx.exp(-p['decay']))
  for i in range(w.shape[0]):
   k=w[i];val=v[i];beta=1/(1+mx.exp(-(k*p['gate']).sum()-2))
   if mode=='delta':h=dec*h+beta*(val-h@k)[:,None]*k[None,:]
   else:
    # Nonsaturated signed neuromodulator, Oja-style bounded trace; inspired by Backpropamine, not exact architecture.
    mod=mx.tanh((k*p['gate']).sum()+1);h=dec*h+mod*(val[:,None]*k[None,:]-(val[:,None]**2)*h)
  if mode=='hebb':h=h*p['alpha']
  out=q@h.T
 return out

def usage(p,out,op,mx):return mx.tanh(mx.concatenate([out,(op[:,None]==mx.arange(4)[None,:]).astype(mx.float32)],axis=-1)@p['u'])@p['v']
def ce(z,y,mx):return (mx.logsumexp(z,axis=-1)-mx.take_along_axis(z,y[:,None],axis=-1)[:,0]).mean()
def fit(mx,seed,mode,address,steps,progress):
 p={k:mx.array(v) for k,v in initial(seed).items()};s=state(p,mx);rng=np.random.default_rng(seed+677);t0=time.monotonic();hist=[]
 for i in range(1,steps+1):
  w,y,q,z,_,_=dataset(rng,8);op=rng.integers(4,size=len(q),dtype=np.int32);w,y,q,z,op=[mx.array(a) for a in (w,y,q,z,op)]
  def loss(pp):
   out=read(pp,w,y,q,mode,address,mx);return ce(out[:,:4]*10,z,mx)+ce(usage(pp,out,op,mx),(z+op)%4,mx)
  l,g=mx.value_and_grad(loss)(p);p,s=adam(p,g,s,mx,.001);realize(mx,p,s)
  if i%100==0 or i==steps:
   v=float(l.item());assert np.isfinite(v);hist.append([i,v]);progress(i)
 return {k:np.array(v) for k,v in p.items()},{'history':hist,'seconds':time.monotonic()-t0,'updates':steps,'store_floats':1024,'parameter_count':sum(v.size for v in p.values()),'scope':'abstract address views, not learned raw-language extraction'}

def evaluate(mx,p,seed,mode,address,split):
 p={k:mx.array(v) for k,v in p.items()};rng=np.random.default_rng(seed+ (83012 if split=='val' else 183012));res={}
 for n in (4,16,32,64):
  counts=np.zeros(6,int);t0=time.monotonic()
  for _ in range(24):
   w,y,q,z,old,ix=dataset(rng,n);op=rng.integers(4,size=n,dtype=np.int32);out=read(p,mx.array(w),mx.array(y),mx.array(q),mode,address,mx);pr=np.array(out[:,:4]).argmax(-1);u=np.array(usage(p,out,mx.array(op),mx)).argmax(-1);counts+=np.array([sum(pr==z),sum(u==(z+op)%4),sum(pr[ix]==z[ix]),sum(pr[ix]==old[ix]),n,len(ix)])
  res[str(n)]={'storage_correct':int(counts[0]),'usage_correct':int(counts[1]),'revision_correct':int(counts[2]),'ghost_correct':int(counts[3]),'n':int(counts[4]),'revision_n':int(counts[5]),'seconds':time.monotonic()-t0}
 return res
