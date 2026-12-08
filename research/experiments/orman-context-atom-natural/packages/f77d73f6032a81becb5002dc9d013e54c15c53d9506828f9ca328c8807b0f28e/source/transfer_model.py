"""Shared atom pointer plus ordered natural-source span head. No gold state at inference."""
import math
import mlx.core as mx
import mlx.nn as nn
from atom_model import Atom
from probe_bank import S

class TransferProbe(nn.Module):
    def __init__(self,atom,d=48):
        super().__init__();self.atom=atom
        self.span=nn.Linear(2*d,d);self.query=nn.Linear(d,S*d);self.key=nn.Linear(d,d);self.stop=nn.Linear(d,S)
    def __call__(self,x,ij,valid,qmask):
        words=mx.any(x!=0,axis=-1)
        h,p,word_scores,_=self.atom.features(x,qmask,words,anchor_mask=words&~qmask)
        b,k,_=ij.shape;d=h.shape[-1]
        def gather(a):return mx.take_along_axis(h,mx.broadcast_to(a[:,:,None],(b,k,d)),axis=1)
        span=nn.gelu(self.span(mx.concatenate([gather(ij[:,:,0]),gather(ij[:,:,1])],axis=-1)))
        z=self.query(p).reshape(b,S,d)@self.key(span).transpose(0,2,1)/math.sqrt(d)
        prior=.5*(mx.take_along_axis(word_scores,ij[:,:,0],axis=1)+mx.take_along_axis(word_scores,ij[:,:,1],axis=1))
        z=z+prior[:,None,:]
        z=mx.concatenate([self.stop(p)[:,:,None],z[:,:,1:]],axis=-1)
        return mx.where(valid[:,None,:],z,-1e9)

def natural_loss(m,x,ij,valid,qmask,target,slots):
    z=m(x,ij,valid,qmask)
    target=target|((slots==0)[:,:,None]&(mx.arange(target.shape[-1])[None,None,:]==0))
    ce=mx.logsumexp(z,axis=-1)-mx.logsumexp(mx.where(target,z,-1e9),axis=-1)
    return mx.mean(mx.sum(ce*slots,axis=1)/mx.maximum(mx.sum(slots,axis=1),1))
