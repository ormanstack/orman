"""Experimental extensions. No changes to the baseline Speech model or tool protocol."""
import math
import mlx.core as mx
import mlx.nn as nn
from speech_model import Speech, DecoderBlock
from model import Core, Block
from speech_bank import V, VOC

class AuxSpeech(Speech):
    """Auxiliary supervision is only used in training; decoding is unchanged."""
    def __init__(self,d):
        super().__init__(d)
        self.route_head=nn.Linear(d,4)
        self.operation_head=nn.Linear(d,6)
    def auxiliary(self,x,previous):
        h,p,valid=self.core(x)
        return self.decode(h,valid,previous),self.route_head(p),self.operation_head(p)

class DeepCore(Core):
    def __init__(self,d,shared):
        super().__init__(d)
        self.shared=shared
        if not shared:self.blocks += [Block(d),Block(d)]
    def __call__(self,x):
        b,w,c=x.shape
        chars=x!=0;valid=mx.any(chars,axis=-1)
        h=self.emb(x)+self.cpos(mx.arange(c))[None,None,:,:]
        h=self.charblock(h.reshape(b*w,c,-1),chars.reshape(b*w,c)).reshape(b,w,c,-1)
        h=mx.sum(h*chars[:,:,:,None],axis=2)/mx.maximum(mx.sum(chars,axis=2,keepdims=True),1)
        h=h+self.wpos(mx.arange(w))[None,:,:]
        for _ in range(2 if self.shared else 1):
            for block in self.blocks:h=block(h,valid)
        h=self.norm(h)
        p=mx.sum(h*valid[:,:,None],axis=1)/mx.maximum(mx.sum(valid,axis=1,keepdims=True),1)
        return h,p,valid

class DeepSpeech(Speech):
    """Four applications per encoder/decoder; shared=two unique blocks, otherwise four."""
    def __init__(self,d,shared):
        super().__init__(d)
        self.core=DeepCore(d,shared)
        self.shared=shared
        if not shared:self.blocks += [DecoderBlock(d),DecoderBlock(d)]
    def decode(self,h,valid,previous):
        b,t=previous.shape;d=h.shape[-1];idx=mx.clip(previous-V,0,h.shape[1]-1)
        copied=mx.take_along_axis(h,mx.broadcast_to(idx[:,:,None],(b,t,d)),axis=1)
        z=mx.where((previous>=V)[:,:,None],self.copy_in(copied),self.token(mx.minimum(previous,V-1)))+self.pos(mx.arange(t))[None,:,:]
        for _ in range(2 if self.shared else 1):
            for block in self.blocks:z=block(z,h,valid)
        z=self.norm(z);copy=self.copy_q(z)@self.copy_k(h).transpose(0,2,1)/math.sqrt(d)
        return mx.concatenate([self.output(z),mx.where(valid[:,None,:],copy,-1e9)],axis=-1)

class FactorPointer(Speech):
    """Learn a generate/copy decision, then a normalized distribution over source words.
    The numeric arm limits *copy* candidates to tokens starting with a digit;
    it does not choose which value or operation, and generation remains unrestricted.
    """
    def __init__(self,d,numeric_only):
        super().__init__(d);self.numeric_only=numeric_only;self.gate=nn.Linear(d,1)
    def candidates(self,x,valid):
        if not self.numeric_only:return valid
        digits=mx.array([VOC[str(i)] for i in range(10)],dtype=mx.int32)
        return valid & mx.any(x[:,:,0][:,:,None]==digits[None,None,:],axis=-1)
    def decode(self,h,valid,previous,candidates=None):
        b,t=previous.shape;d=h.shape[-1];idx=mx.clip(previous-V,0,h.shape[1]-1)
        copied=mx.take_along_axis(h,mx.broadcast_to(idx[:,:,None],(b,t,d)),axis=1)
        z=mx.where((previous>=V)[:,:,None],self.copy_in(copied),self.token(mx.minimum(previous,V-1)))+self.pos(mx.arange(t))[None,:,:]
        for block in self.blocks:z=block(z,h,valid)
        z=self.norm(z);g=self.gate(z)
        norm=mx.logsumexp(mx.concatenate([mx.zeros_like(g),g],axis=-1),axis=-1,keepdims=True)
        mask=valid if candidates is None else candidates
        anycopy=mx.any(mask,axis=1)[:,None,None]
        vocab=self.output(z);vocab=vocab-mx.logsumexp(vocab,axis=-1,keepdims=True)
        copy=self.copy_q(z)@self.copy_k(h).transpose(0,2,1)/math.sqrt(d)
        copy=mx.where(mask[:,None,:],copy,-1e9)
        copy=copy-mx.logsumexp(copy,axis=-1,keepdims=True)+g-norm
        copy=mx.where(mask[:,None,:],copy,-1e9)
        return mx.concatenate([vocab-mx.where(anycopy,norm,0.),copy],axis=-1)
    def __call__(self,x,previous):
        h,valid=self.encode(x)
        return self.decode(h,valid,previous,self.candidates(x,valid))

def build(d,variant):
    if variant=='auxiliary':return AuxSpeech(d)
    if variant in ('deep_shared','deep_distinct'):return DeepSpeech(d,variant=='deep_shared')
    if variant in ('pointer_gate','pointer_numeric'):return FactorPointer(d,variant=='pointer_numeric')
    return Speech(d)
