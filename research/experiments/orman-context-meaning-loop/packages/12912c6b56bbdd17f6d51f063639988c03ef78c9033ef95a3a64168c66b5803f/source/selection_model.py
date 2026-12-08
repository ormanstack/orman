"""Factorial selection-head intervention. No labels or gold state in forward."""
import math
import mlx.core as mx
import mlx.nn as nn
from transfer_model import TransferProbe
from probe_bank import S

class SelectionProbe(TransferProbe):
    def __init__(self,atom,mode,d=48):
        super().__init__(atom,d); self.mode=mode
        if mode in ('R','A'):
            self.feedback=nn.Linear(d,d,bias=False)
    def __call__(self,x,ij,valid,qmask,return_word_scores=False):
        if self.mode=='M':
            return super().__call__(x,ij,valid,qmask,return_word_scores)
        words=mx.any(x!=0,axis=-1)
        h,p,w,_=self.atom.features(x,qmask,words,anchor_mask=words&~qmask)
        b,k,_=ij.shape; d=h.shape[-1]; scale=math.sqrt(d)
        def gather(a): return mx.take_along_axis(h,mx.broadcast_to(a[:,:,None],(b,k,d)),axis=1)
        span=nn.gelu(self.span(mx.concatenate([gather(ij[:,:,0]),gather(ij[:,:,1])],axis=-1)))
        key=self.key(span)
        prior=.5*(mx.take_along_axis(w,ij[:,:,0],axis=1)+mx.take_along_axis(w,ij[:,:,1],axis=1))
        queries=self.query(p).reshape(b,S,d)
        use_q=self.mode in ('Q','A'); use_r=self.mode in ('R','A')
        acc=mx.zeros_like(p); result=[]
        for i in range(S):
            state=p+acc
            query=queries[:,i,:]+acc
            if use_q:
                att=(query[:,None,:]@h.transpose(0,2,1)).squeeze(1)/scale
                att=mx.softmax(mx.where(qmask,att,-1e9),axis=-1)
                context=(att[:,None,:]@h).squeeze(1)
                query=query+context; state=state+context
            scores=(query[:,None,:]@key.transpose(0,2,1)).squeeze(1)/scale+prior
            z=mx.concatenate([self.stop(state)[:,i:i+1],scores[:,1:]],axis=-1)
            z=mx.where(valid,z,-1e9); result.append(z)
            if use_r and i<S-1:
                # Soft model-predicted distribution, including STOP; STOP contributes zero.
                # Same recurrence during training and inference, no teacher forcing.
                prob=mx.softmax(z,axis=-1)
                read=(prob[:,None,1:]@key[:,1:,:]).squeeze(1)
                acc=acc+self.feedback(read)
        z=mx.stack(result,axis=1)
        return (z,w) if return_word_scores else z
