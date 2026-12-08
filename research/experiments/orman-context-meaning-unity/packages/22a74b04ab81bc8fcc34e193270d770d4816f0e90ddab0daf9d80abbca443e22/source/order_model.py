"""Slot-specific question position and source alignment. No target or clause parser at inference."""
import math
import mlx.core as mx
import mlx.nn as nn
from selection_model import SelectionProbe
from probe_bank import S

class OrderProbe(SelectionProbe):
    def __init__(self,atom,mode,d=48):
        super().__init__(atom,'Q',d); self.order_mode=mode
        if mode in ('P','PL','T'):
            self.position=nn.Linear(3,S,bias=False)
    def __call__(self,x,ij,valid,qmask,return_word_scores=False,return_focus=False):
        mode=self.order_mode
        if mode=='Q': return super().__call__(x,ij,valid,qmask,return_word_scores)
        words=mx.any(x!=0,axis=-1); source=words&~qmask
        local_align=mode in ('L','PL','T')
        features=self.atom.features(x,qmask,words,anchor_mask=source,return_local=local_align)
        h,p,w,_=features[:4]; b,k,_=ij.shape; d=h.shape[-1]; scale=math.sqrt(d)
        def gather(a): return mx.take_along_axis(h,mx.broadcast_to(a[:,:,None],(b,k,d)),axis=1)
        def span_prior(a): return .5*(mx.take_along_axis(a,ij[:,:,0],axis=1)+mx.take_along_axis(a,ij[:,:,1],axis=1))
        key=self.key(nn.gelu(self.span(mx.concatenate([gather(ij[:,:,0]),gather(ij[:,:,1])],axis=-1))))
        prior=span_prior(w); queries=self.query(p).reshape(b,S,d)
        if mode in ('P','PL','T'):
            r=(mx.cumsum(qmask.astype(mx.float32),axis=1)-.5)/mx.maximum(mx.sum(qmask,axis=1,keepdims=True),1)
            bias=self.position(mx.stack([r,r*r,mx.ones_like(r)],axis=-1)).transpose(0,2,1)
        if local_align:
            v=self.atom.match(features[4]); v=v/mx.sqrt(mx.sum(v*v,axis=-1,keepdims=True)+1e-6)
            sim=8.0*(v@v.transpose(0,2,1))
        result=[]; focus=[]
        for i in range(S):
            query=queries[:,i,:]; att=(query[:,None,:]@h.transpose(0,2,1)).squeeze(1)/scale
            if mode in ('P','PL','T'): att=att+bias[:,i,:]
            logatt=mx.where(qmask,att,-1e9); logatt=logatt-mx.logsumexp(logatt,axis=-1,keepdims=True)
            focus.append(logatt)
            context=(mx.exp(logatt)[:,None,:]@h).squeeze(1); state=p+context; query=query+context
            sp=prior
            if local_align:
                # Slot-specific learned question focus controls which source words align.
                anchor=mx.where(source,mx.logsumexp(sim+logatt[:,None,:],axis=-1),0.)
                shifts=[]
                for delta in range(-3,4):
                    if delta<0: shifts.append(mx.concatenate([mx.zeros_like(anchor[:,:-delta]),anchor[:,:delta]],axis=1))
                    elif delta>0: shifts.append(mx.concatenate([anchor[:,delta:],mx.zeros_like(anchor[:,:delta])],axis=1))
                    else: shifts.append(anchor)
                alignment=mx.sum(mx.stack(shifts,axis=-1)*self.atom.offset_weights(state)[:,None,:],axis=-1)
                sp=sp+span_prior(alignment)
            scores=(query[:,None,:]@key.transpose(0,2,1)).squeeze(1)/scale+sp
            z=mx.concatenate([self.stop(state)[:,i:i+1],scores[:,1:]],axis=-1)
            result.append(mx.where(valid,z,-1e9))
        z=mx.stack(result,axis=1)
        if return_focus:return z,mx.stack(focus,axis=1)
        return (z,w) if return_word_scores else z
