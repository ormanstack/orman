import numpy as np
from data import D,Q,A,V

def init(seed,mechanism,copy):
 r=np.random.default_rng(seed);p={}
 def w(k,shape,scale=.05):p[k]=(r.normal(0,scale,shape)).astype('float32')
 for k,s in [('E',(V,D)),('PE',(Q,D)),('PD',(A,D)),('O',(D,V))]:w(k,s)
 for block in ['enc','dec','cross']:
  for k in 'qkvo':w(block+k,(D,D))
  if block!='cross':w(block+'u',(D,D*4));w(block+'d',(D*4,D))
 if mechanism!='surface':
  w('slots',(4,D));w('sq',(D,D));w('sk',(D,D));w('sv',(D,D))
 if copy!='none':
  w('pq',(D,D));w('pk',(D,D));w('gate',(D,1))
 if copy in ('address','edit'):
  w('rq',(D,D));w('rk',(D,D));p['shift']=np.array(-1.,np.float32)
 if copy=='edit':
  w('src',(V,8));w('dst',(V,8));w('edit',(D,8),.1)
 return p

def norm(z,x):
 z=z-z.mean(-1,keepdims=True);return z/x.sqrt((z*z).mean(-1,keepdims=True)+1e-5)
def soft(z,x):
 z=z-z.max(-1,keepdims=True);z=x.exp(z);return z/z.sum(-1,keepdims=True)
def sig(z,x):return 1/(1+x.exp(-z))
def att(q,k,v,mask,x):
 s=q@k.transpose(0,2,1)*D**-.5;return soft(x.where(mask,s,-1e9),x)@v

def encode(p,q,x,mechanism,pos_ids=None):
 mask=q!=0;z=p['E'][q]+(p['PE'][:q.shape[1]] if pos_ids is None else p['PE'][pos_ids]);h=norm(z,x);z=z+att(h@p['encq'],h@p['enck'],h@p['encv'],mask[:,None,:],x)@p['enco'];z=z+x.tanh(norm(z,x)@p['encu'])@p['encd'];h=norm(z,x)
 if mechanism=='surface':s=h;sm=mask
 else:
  sq=x.broadcast_to(p['slots'][None,:,:],(q.shape[0],4,D));s=norm(sq+att(sq@p['sq'],h@p['sk'],h@p['sv'],mask[:,None,:],x),x);sm=x.ones((q.shape[0],4),dtype=x.bool_)
 return h,s,sm

def forward(p,q,y,x,mechanism,copy,pos_ids=None,trace=False):
 h,s,sm=encode(p,q,x,mechanism,pos_ids);n=y.shape[1];z=p['E'][y]+p['PD'][:n];u=norm(z,x);ix=x.arange(n);z=z+att(u@p['decq'],u@p['deck'],u@p['decv'],ix[:,None]>=ix[None,:],x)@p['deco'];z=z+att(norm(z,x)@p['crossq'],s@p['crossk'],s@p['crossv'],sm[:,None,:],x)@p['crosso'];z=norm(z+x.tanh(norm(z,x)@p['decu'])@p['decd'],x);v=soft(z@p['O'],x)
 if copy=='none':return x.log(v+1e-9),s
 score=(z@p['pq'])@(h@p['pk']).transpose(0,2,1)*D**-.5;mask=q!=0
 if copy in ('address','edit'):
  if mechanism=='surface': pooled=(s*sm[:,:,None]).sum(1)/x.maximum(sm.sum(1,keepdims=True),1)
  else:pooled=s.mean(1)
  role=soft(x.where(mask,((pooled@p['rq'])[:,None,:]@(h@p['rk']).transpose(0,2,1))[:,0,:]*D**-.5,-1e9),x)
  # soft local envelope with zero padding, no circular wrap
  zero=x.zeros_like(role[:,:1]);r1=x.concatenate([zero,role[:,:-1]],1);r2=x.concatenate([role[:,1:],zero],1);envelope=role+.5*(r1+r2);base=score+x.log(envelope[:,None,:]+1e-7);alphas=[]
  for t in range(n):
   st=base[:,t,:]
   if t:
    prev=alphas[-1];shift=x.concatenate([zero,prev[:,:-1]],1);st=st+sig(p['shift'],x)*x.log(shift+1e-5)
   alphas.append(soft(x.where(mask,st,-1e9),x))
  alpha=x.stack(alphas,1)
 else:alpha=soft(x.where(mask[:,None,:],score,-1e9),x)
 cp=alpha@(q[:,:,None]==x.arange(V)[None,None,:]).astype(x.float32)
 if copy=='edit':
  # trainable low-rank, context-conditioned transition from copied char to output char
  ctx=z@p['edit'];tr=(ctx[:,:,None,:]*p['src'][None,None,:,:])@p['dst'].T+6*x.eye(V)[None,None,:,:];cp=(cp[:,:,None,:]@soft(tr,x))[:,:,0,:]
 g=sig(z@p['gate'],x);logp=x.log(g*v+(1-g)*cp+1e-9)
 if trace:return logp,s,alpha,g
 return logp,s

def loss(p,q,y,pos,neg,x,mechanism,copy):
 z,s=forward(p,q,y[:,:-1],x,mechanism,copy);labels=y[:,1:];m=labels!=0;ce=-x.take_along_axis(z,labels[:,:,None],axis=-1)[:,:,0];l=(ce*m).sum()/x.maximum(m.sum(),1)
 if mechanism=='contrast':
  _,ps,_=encode(p,pos,x,mechanism);_,ns,_=encode(p,neg,x,mechanism)
  def vec(a):a=a.reshape(a.shape[0],-1);return a/x.sqrt((a*a).sum(-1,keepdims=True)+1e-6)
  u,v,w=map(vec,(s,ps,ns));a=(u*v).sum(-1)*10;b=(u*w).sum(-1)*10;l=l+.2*x.log(1+x.exp(b-a)).mean()
 return l
