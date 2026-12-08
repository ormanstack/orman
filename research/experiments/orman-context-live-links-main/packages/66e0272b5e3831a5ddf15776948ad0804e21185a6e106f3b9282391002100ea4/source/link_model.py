"""A: exact previous control. B: question-conditioned attention.
C: B + parallel latent slots. D: B + sequential gated slots.
All arms optimize only answer-span likelihood. No annotated state input.
Memory writes use local word embeddings before bidirectional context mixing.
The final decoder also reads contextual source spans: not a strict bottleneck.
"""
import math
import mlx.core as mx
import mlx.nn as nn
from context_model import ContextProbe
from probe_bank import S
from link_bank import TURNS
M=4

def masked_mean(x,mask):
    return mx.sum(x*mask[:,:,None],axis=1)/mx.maximum(mx.sum(mask,axis=1,keepdims=True),1)

class LinkProbe(ContextProbe):
    def __init__(self,d=48,arm='A'):
        super().__init__(d)
        self.arm=arm
        if arm!='A':
            self.question_query=nn.Linear(d,d)
            self.history_key=nn.Linear(d,d)
            self.question_mix=nn.Linear(2*d,d)
        if arm in ('C','D'):
            self.slot_seed=nn.Embedding(M,d)
            self.write_query=nn.Linear(d,d)
            self.write_key=nn.Linear(d,d)
            self.write_value=nn.Linear(d,d)
            self.slot_read_query=nn.Linear(d,d)
            self.slot_read_key=nn.Linear(d,d)
            self.slot_mix=nn.Linear(2*d,d)
        if arm=='D':
            self.write_gate=nn.Linear(3*d,d)
            self.write_proposal=nn.Linear(2*d,d)
    def __call__(self,x,ij,valid,turn,zero_memory=False):
        if self.arm=='A':
            return super().__call__(x,ij,valid,False)
        h,p,word_valid,local=self.core(x,return_local=True)
        b,k,_=ij.shape;d=h.shape[-1]
        last=mx.max(turn,axis=1,keepdims=True)
        qmask=word_valid&(turn==last)
        history=word_valid&(turn>=0)&(turn<last)
        q=masked_mean(h,qmask)
        scores=self.question_query(q)[:,None,:]@self.history_key(h).transpose(0,2,1)/math.sqrt(d)
        att=mx.softmax(mx.where(history[:,None,:],scores,-1e9),axis=-1)
        seen=(att@h)[:,0,:]*mx.any(history,axis=1)[:,None]
        q=nn.gelu(self.question_mix(mx.concatenate([q,seen],axis=-1)))
        if self.arm in ('C','D'):
            seed=mx.broadcast_to(self.slot_seed(mx.arange(M))[None,:,:],(b,M,d))
            keys=self.write_key(local);values=self.write_value(local)
            def read_source(slots,mask):
                logits=self.write_query(slots)@keys.transpose(0,2,1)/math.sqrt(d)
                weight=mx.softmax(mx.where(mask[:,None,:],logits,-1e9),axis=-1)
                return weight@values
            if self.arm=='C':
                slots=seed+read_source(seed,history)*mx.any(history,axis=1)[:,None,None]
            else:
                slots=seed
                for t in range(TURNS):
                    mask=history&(turn==t)
                    content=read_source(slots,mask)
                    gate=mx.sigmoid(self.write_gate(mx.concatenate([slots,content,seed],axis=-1)))
                    proposal=mx.tanh(self.write_proposal(mx.concatenate([content,seed],axis=-1)))
                    gate=gate*mx.any(mask,axis=1)[:,None,None]
                    slots=slots+gate*(proposal-slots)
            read_logits=self.slot_read_query(q)[:,None,:]@self.slot_read_key(slots).transpose(0,2,1)/math.sqrt(d)
            read=(mx.softmax(read_logits,axis=-1)@slots)[:,0,:]
            if zero_memory: read=mx.zeros_like(read)
            q=nn.gelu(self.slot_mix(mx.concatenate([q,read],axis=-1)))
        def gather(a):return mx.take_along_axis(h,mx.broadcast_to(a[:,:,None],(b,k,d)),axis=1)
        span=nn.gelu(self.span(mx.concatenate([gather(ij[:,:,0]),gather(ij[:,:,1])],axis=-1)))
        states=self.state_head(span) # inherited, not trained or used in this lab
        logits=self.query(q).reshape(b,S,d)@self.key(span).transpose(0,2,1)/math.sqrt(d)
        logits=mx.concatenate([self.stop(q)[:,:,None],logits[:,:,1:]],axis=-1)
        return mx.where(valid[:,None,:],logits,-1e9),states

def objective(model,x,ij,valid,target,state,slots,turn,arm):
    logits,states=model(x,ij,valid,turn)
    target=target|((slots==0)[:,:,None]&(mx.arange(target.shape[-1])[None,None,:]==0))
    ce=mx.logsumexp(logits,axis=-1)-mx.logsumexp(mx.where(target,logits,-1e9),axis=-1)
    primary=mx.mean(mx.sum(ce*slots,axis=1)/mx.maximum(mx.sum(slots,axis=1),1))
    return primary+0.*mx.sum(states)
