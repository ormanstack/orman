"""2x2 learned scope calibration. The reader and auxiliary word task are unchanged.
All arms have identical parameter shapes. Threshold is learned from raw context/question,
not from candidate counts, gold anchors, or a hand-coded Turkish rule.
"""
import math
import mlx.core as mx
import mlx.nn as nn
from contrasts_model import ContrastsProbe
from scope_model import ScopeProbe

class DecisionProbe(ContrastsProbe):
    def __init__(self,atom,mode,d=48):
        super().__init__(atom,'L',d)
        self.decision_mode=mode
        self.ref_threshold=nn.Linear(2*d,1)
    def focused(self,x,ij,valid,qmask):
        if self.decision_mode=='E':return super().focused(x,ij,valid,qmask)
        f,z=ScopeProbe.focused(self,x,ij,valid,qmask)
        words=mx.any(x!=0,axis=-1);source=words&~qmask
        _,_,_,_,local=self.atom.features(x,qmask,words,anchor_mask=source,return_local=True)
        s0=local*source[:,:,None];n=s0.shape[1];near=[]
        for delta in range(-2,3):
            if delta<0:near.append(mx.concatenate([mx.zeros_like(s0[:,:-delta]),s0[:,:n+delta]],axis=1))
            elif delta>0:near.append(mx.concatenate([s0[:,delta:],mx.zeros_like(s0[:,:delta])],axis=1))
            else:near.append(s0)
        s=self.source_key(nn.gelu(self.source_window(mx.concatenate(near,axis=-1))))
        w=mx.softmax(mx.where(qmask,self.predicate_weight(local).squeeze(-1),-1e9),axis=-1)
        p0=self.predicate_key((w[:,None,:]@local).squeeze(1));p=mx.broadcast_to(p0[:,None,:],s.shape)
        if self.decision_mode in ('N','NT'):
            # Equal RMS magnitude, keeping the baseline feature scale trainable downstream.
            def unit(t):return math.sqrt(t.shape[-1])*t/mx.sqrt(mx.sum(t*t,axis=-1,keepdims=True)+1e-6)
            s,p=unit(s),unit(p)
        fs=self.compat_out(nn.gelu(self.compat(mx.concatenate([s,p,s*p],axis=-1)))).squeeze(-1)
        if self.decision_mode in ('T','NT'):
            context=mx.sum(s0,axis=1)/mx.maximum(mx.sum(source,axis=1,keepdims=True),1)
            threshold=self.ref_threshold(mx.concatenate([p0,context],axis=-1))
            fs=fs-threshold
        return mx.where(source,fs,f),z
