"""Trainable content alignment; no string matching or fixed value offsets at inference."""
import math
import mlx.core as mx
import mlx.nn as nn
from model import Core

class Atom(nn.Module):
    def __init__(self,arm,d=48):
        super().__init__(); self.arm=arm; self.core=Core(d); self.q=nn.Linear(d,d); self.k=nn.Linear(d,d)
        if arm in ('C','D'):
            self.match=nn.Linear(d,d,bias=False)
            self.query_weight=nn.Linear(d,1)
            self.offset_weights=nn.Linear(d,7)
    def __call__(self,x,qmask,mask):
        _,_,z,a=self.features(x,qmask,mask)
        return z,a
    def features(self,x,qmask,mask,anchor_mask=None,return_local=False):
        h,p,valid,local=self.core(x,return_local=True)
        p=mx.sum(h*qmask[:,:,None],axis=1)/mx.maximum(mx.sum(qmask,axis=1,keepdims=True),1)
        logits=mx.sum(self.k(h)*self.q(p)[:,None,:],axis=-1)/math.sqrt(h.shape[-1])
        if self.arm=='B':return h,p,mx.where(mask,logits,-1e9),mx.zeros_like(logits)
        # Position-free shared character features for content alignment.
        local=local-self.core.wpos(mx.arange(x.shape[1]))[None,:,:]
        k=self.match(local); k=k/mx.sqrt(mx.sum(k*k,axis=-1,keepdims=True)+1e-6)
        similarity=8.0*(k@k.transpose(0,2,1))
        qw=mx.where(qmask,self.query_weight(h).squeeze(-1),-1e9)
        qw=qw-mx.logsumexp(qw,axis=-1,keepdims=True)
        anchor=mx.logsumexp(similarity+qw[:,None,:],axis=-1)
        # All seven relative offsets are learnable; no word is designated as the value.
        a=mx.where(mask if anchor_mask is None else anchor_mask,anchor,0.)
        shifted=[]
        for delta in range(-3,4):
            if delta<0: shifted.append(mx.concatenate([mx.zeros_like(a[:,:-delta]),a[:,:delta]],axis=1))
            elif delta>0: shifted.append(mx.concatenate([a[:,delta:],mx.zeros_like(a[:,:delta])],axis=1))
            else: shifted.append(a)
        offsets=mx.stack(shifted,axis=-1)
        logits=logits+mx.sum(offsets*self.offset_weights(p)[:,None,:],axis=-1)
        result=(h,p,mx.where(mask,logits,-1e9),mx.where(mask,anchor,-1e9))
        return (*result,local) if return_local else result

def objective(model,x,qmask,mask,y,anchor_y):
    logits,anchor=model(x,qmask,mask)
    primary=mx.mean(mx.logsumexp(logits,axis=-1)-mx.logsumexp(mx.where(y,logits,-1e9),axis=-1))
    if model.arm=='D':
        aux=mx.logsumexp(anchor,axis=-1)-mx.logsumexp(mx.where(anchor_y,anchor,-1e9),axis=-1)
        primary=primary+0.5*mx.mean(aux)
    return primary
