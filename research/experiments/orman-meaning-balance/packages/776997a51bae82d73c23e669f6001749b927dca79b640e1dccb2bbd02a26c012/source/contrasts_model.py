"""Local scope baseline vs per-source query attention. No lexical rules or gold inputs."""
import math
import mlx.core as mx
import mlx.nn as nn
from dimensions_model import DimensionsProbe,objective

class ContrastsProbe(DimensionsProbe):
    def __init__(self,atom,mode,d=48):
        super().__init__(atom,'LC' if mode in ('LC','AC') else 'L',d)
        self.contrast_mode=mode
        # All arms instantiate identical parameter shapes.
        self.ref_q=nn.Linear(d,d);self.ref_k=nn.Linear(d,d);self.ref_v=nn.Linear(d,d)
        self.ref_global=nn.Linear(d,d);self.ref_mix=nn.Linear(4*d,d);self.ref_out=nn.Linear(d,1)
    def focused(self,x,ij,valid,qmask):
        f,z=super().focused(x,ij,valid,qmask)
        if self.contrast_mode not in ('A','AC'):return f,z
        words=mx.any(x!=0,axis=-1);source=words&~qmask
        h,p,_,_,local=self.atom.features(x,qmask,words,anchor_mask=source,return_local=True)
        # A source-specific view of the entire question; contextual question values can encode polarity.
        q=self.ref_q(local);k=self.ref_k(local);scale=math.sqrt(q.shape[-1])
        logits=q@k.transpose(0,2,1)/scale
        weight=mx.softmax(mx.where(qmask[:,None,:],logits,-1e9),axis=-1)
        att=weight@self.ref_v(h);g=mx.broadcast_to(self.ref_global(p)[:,None,:],att.shape)
        delta=self.ref_out(nn.gelu(self.ref_mix(mx.concatenate([q,att,g,q*att],axis=-1)))).squeeze(-1)
        return mx.where(source,f+delta,f),z
