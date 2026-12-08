"""Factorized local source/query compatibility, with an independent pair-loss switch.
All arms share shapes; neither gold anchors nor relation IDs are used in inference.
"""
import mlx.core as mx
import mlx.nn as nn
from scope_model import ScopeProbe
from loop_model import loss as loop_loss
from domain_model import weak_nll

class DimensionsProbe(ScopeProbe):
    def __init__(self,atom,mode,d=48):
        super().__init__(atom,'Q',d);self.dim_mode=mode
        self.source_window=nn.Linear(5*d,d)
        self.predicate_weight=nn.Linear(d,1)
        self.predicate_key=nn.Linear(d,d)
        self.source_key=nn.Linear(d,d)
        self.compat=nn.Linear(3*d,d);self.compat_out=nn.Linear(d,1)
    def focused(self,x,ij,valid,qmask):
        f,z=super().focused(x,ij,valid,qmask)
        if self.dim_mode not in ('L','LC'):return f,z
        words=mx.any(x!=0,axis=-1);source=words&~qmask
        # Atom's returned local representation has word position subtracted.
        _,_,_,_,local=self.atom.features(x,qmask,words,anchor_mask=source,return_local=True)
        s0=local*source[:,:,None]
        n=s0.shape[1];near=[]
        for delta in getattr(self,"source_offsets",range(-2,3)):
            if delta<0:near.append(mx.concatenate([mx.zeros_like(s0[:,:-delta]),s0[:,:n+delta]],axis=1))
            elif delta>0:near.append(mx.concatenate([s0[:,delta:],mx.zeros_like(s0[:,:delta])],axis=1))
            else:near.append(s0)
        s=self.source_key(nn.gelu(self.source_window(mx.concatenate(near,axis=-1))))
        w=mx.softmax(mx.where(qmask,self.predicate_weight(local).squeeze(-1),-1e9),axis=-1)
        p=self.predicate_key((w[:,None,:]@local).squeeze(1));p=mx.broadcast_to(p[:,None,:],s.shape)
        fs=self.compat_out(nn.gelu(self.compat(mx.concatenate([s,p,s*p],axis=-1)))).squeeze(-1)
        return mx.where(source,fs,f),z

def objective(m,x,ij,v,q,y,slots,focus,read,annotated):
    base=loop_loss(m,x,ij,v,q,y,slots);f,z=m.focused(x,ij,v,q)
    mask=mx.any(x!=0,axis=-1);pos=mask&focus;neg=mask&~focus
    fl=mx.sum(nn.softplus(-f)*pos,axis=1)/mx.maximum(mx.sum(pos,axis=1),1)+mx.sum(nn.softplus(f)*neg,axis=1)/mx.maximum(mx.sum(neg,axis=1),1)
    safe=read|(~focus[:,:,None]&(mx.arange(z.shape[-1])[None,None,:]==1))
    ce=mx.logsumexp(z,axis=-1)-mx.logsumexp(mx.where(safe,z,-1e9),axis=-1)
    rl=mx.sum(ce*focus,axis=1)/mx.maximum(mx.sum(focus,axis=1),1)
    result=base+mx.sum((fl+rl)*annotated)/mx.maximum(mx.sum(annotated),1)
    if m.weak_human:
        human=1-annotated;result=result+.5*mx.sum(weak_nll(f,z,q,y,slots)*human)/mx.maximum(mx.sum(human),1)
    if m.dim_mode in ('QC','LC'):
        # Consecutive rows in synthetic batches share the same exact context.
        # Human batches are never paired; their auxiliary loss is zero.
        change=focus[::2].astype(mx.float32)-focus[1::2].astype(mx.float32)
        active=(mx.abs(change)>0)&(annotated[::2,None]>0)&(annotated[1::2,None]>0)
        delta=f[::2]-f[1::2]
        pair=mx.sum(nn.softplus(1.-change*delta)*active)/mx.maximum(mx.sum(active),1)
        result=result+.5*pair
    return result
