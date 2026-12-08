"""A: single per-source score. D: independent excitation/inhibition logits.
Both have identical parameters; no gold polarity, candidate count, or lexical rules.
Only final target labels supervise the two channels; their semantics are not guaranteed.
"""
import math
import mlx.core as mx
import mlx.nn as nn
from contrasts_model import ContrastsProbe
from dimensions_model import DimensionsProbe

class AlternativesProbe(ContrastsProbe):
    def __init__(self,atom,mode,d=48):
        super().__init__(atom,'A',d)
        self.alternative_mode=mode
        self.inhibit_out=nn.Linear(d,1)
    def channels(self,x,ij,valid,qmask):
        f,z=DimensionsProbe.focused(self,x,ij,valid,qmask)
        words=mx.any(x!=0,axis=-1);source=words&~qmask
        h,p,_,_,local=self.atom.features(x,qmask,words,anchor_mask=source,return_local=True)
        q=self.ref_q(local);k=self.ref_k(local)
        weight=mx.softmax(mx.where(qmask[:,None,:],q@k.transpose(0,2,1)/math.sqrt(q.shape[-1]),-1e9),axis=-1)
        att=weight@self.ref_v(h);g=mx.broadcast_to(self.ref_global(p)[:,None,:],att.shape)
        hidden=nn.gelu(self.ref_mix(mx.concatenate([q,att,g,q*att],axis=-1)))
        e=f+self.ref_out(hidden).squeeze(-1);i=self.inhibit_out(hidden).squeeze(-1)
        # logit(sigmoid(e)*sigmoid(-i)); stable and compatible with the existing BCE/decoder.
        net=-mx.logsumexp(mx.stack([-e,i,i-e],axis=-1),axis=-1) if self.alternative_mode in ('D','DS') else e
        return mx.where(source,net,f),z,e,i
    def focused(self,x,ij,valid,qmask):
        f,z,_,_=self.channels(x,ij,valid,qmask);return f,z
