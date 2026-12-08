"""A/B/C share the same encoder and heads. Only training objective and predicted gate differ."""
import math
import mlx.core as mx
import mlx.nn as nn
from model import Core
from probe_bank import S

class ContextProbe(nn.Module):
    def __init__(self,d=48):
        super().__init__()
        self.core=Core(d)
        self.span=nn.Linear(2*d,d)
        self.state_head=nn.Linear(d,3)
        self.query=nn.Linear(d,S*d)
        self.key=nn.Linear(d,d)
        self.stop=nn.Linear(d,S)
    def __call__(self,x,ij,valid,use_state=False):
        h,p,_=self.core(x)
        b,k,_=ij.shape;d=h.shape[-1]
        def gather(a):return mx.take_along_axis(h,mx.broadcast_to(a[:,:,None],(b,k,d)),axis=1)
        span=nn.gelu(self.span(mx.concatenate([gather(ij[:,:,0]),gather(ij[:,:,1])],axis=-1)))
        state=self.state_head(span)
        logits=self.query(p).reshape(b,S,d)@self.key(span).transpose(0,2,1)/math.sqrt(d)
        if use_state:
            # Model's own probabilities only. A stale span is discouraged, never banned.
            pr=mx.softmax(state,axis=-1)
            gate=.05+.95*(pr[:,:,1]+.5*pr[:,:,0])
            logits=logits+mx.log(gate)[:,None,:]
        logits=mx.concatenate([self.stop(p)[:,:,None],logits[:,:,1:]],axis=-1)
        return mx.where(valid[:,None,:],logits,-1e9),state

def objective(model,x,ij,valid,target,state,slots,arm):
    logits,states=model(x,ij,valid,arm=='C')
    # Multiple occurrences/inflections of the same labelled answer are equivalent targets.
    # Unsupervised slots use STOP as a finite dummy target to avoid inf*0.
    target=target|((slots==0)[:,:,None]&(mx.arange(target.shape[-1])[None,None,:]==0))
    ce=mx.logsumexp(logits,axis=-1)-mx.logsumexp(mx.where(target,logits,-1e9),axis=-1)
    primary=mx.mean(mx.sum(ce*slots,axis=1)/mx.maximum(mx.sum(slots,axis=1),1))
    if arm=='A':return primary+0.*mx.sum(states)
    # Unmarked spans are NOT linguistically invalid. Class 0 denotes no explicit annotation.
    # Balance known active/stale separately; give unmarked background half a class weight.
    legal=valid&(mx.arange(valid.shape[-1])[None,:]!=0)
    loss=nn.losses.cross_entropy(states,state,reduction='none')
    aux=mx.array(0.);den=mx.array(0.)
    for c,weight in [(0,.5),(1,1.),(2,1.)]:
        mask=legal&(state==c);count=mx.sum(mask)
        aux=aux+weight*mx.sum(loss*mask)/mx.maximum(count,1)
        den=den+weight*(count>0)
    return primary+.35*aux/mx.maximum(den,1.)
