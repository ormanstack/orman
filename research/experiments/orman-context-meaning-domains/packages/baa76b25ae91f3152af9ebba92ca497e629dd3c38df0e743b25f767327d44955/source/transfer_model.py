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
    def __call__(self,x,ij,valid,qmask,return_word_scores=False):
        words=mx.any(x!=0,axis=-1)
        h,p,word_scores,_=self.atom.features(x,qmask,words,anchor_mask=words&~qmask)
        b,k,_=ij.shape;d=h.shape[-1]
        def gather(a):return mx.take_along_axis(h,mx.broadcast_to(a[:,:,None],(b,k,d)),axis=1)
        span=nn.gelu(self.span(mx.concatenate([gather(ij[:,:,0]),gather(ij[:,:,1])],axis=-1)))
        z=self.query(p).reshape(b,S,d)@self.key(span).transpose(0,2,1)/math.sqrt(d)
        prior=.5*(mx.take_along_axis(word_scores,ij[:,:,0],axis=1)+mx.take_along_axis(word_scores,ij[:,:,1],axis=1))
        z=z+prior[:,None,:]
        z=mx.concatenate([self.stop(p)[:,:,None],z[:,:,1:]],axis=-1)
        z=mx.where(valid[:,None,:],z,-1e9)
        return (z,word_scores) if return_word_scores else z

def natural_loss(m,x,ij,valid,qmask,target,slots):
    z=m(x,ij,valid,qmask)
    target=target|((slots==0)[:,:,None]&(mx.arange(target.shape[-1])[None,None,:]==0))
    ce=mx.logsumexp(z,axis=-1)-mx.logsumexp(mx.where(target,z,-1e9),axis=-1)
    return mx.mean(mx.sum(ce*slots,axis=1)/mx.maximum(mx.sum(slots,axis=1),1))


def joint_loss(m,x,ij,valid,qmask,target,slots):
    # Supervise the atom pointer using the same source-span labels, without new text or labels.
    z,w=m(x,ij,valid,qmask,return_word_scores=True)
    target=target|((slots==0)[:,:,None]&(mx.arange(target.shape[-1])[None,None,:]==0))
    ce=mx.logsumexp(z,axis=-1)-mx.logsumexp(mx.where(target,z,-1e9),axis=-1)
    primary=mx.mean(mx.sum(ce*slots,axis=1)/mx.maximum(mx.sum(slots,axis=1),1))
    # A word is positive for a slot if it lies inside an annotated answer span.
    pos=mx.arange(x.shape[1])[None,None,None,:]
    covers=(pos>=ij[:,None,:,0,None])&(pos<=ij[:,None,:,1,None])
    non_stop=mx.arange(target.shape[-1])[None,None,:]!=0
    positive=mx.any(covers&(target&non_stop)[:,:,:,None],axis=2)
    real=mx.any(positive,axis=-1)
    eligible=mx.any(x!=0,axis=-1)&~qmask
    scores=mx.where(eligible,w,-1e9)
    # Stop/unused slots have zero loss; valid training targets all precede the question.
    safe=positive|(~real[:,:,None]&eligible[:,None,:])
    per=mx.logsumexp(scores,axis=-1)[:,None]-mx.logsumexp(mx.where(safe,scores[:,None,:],-1e9),axis=-1)
    auxiliary=mx.mean(mx.sum(mx.where(real,per,0.),axis=1)/mx.maximum(mx.sum(real,axis=1),1))
    return primary+.5*auxiliary
