"""Matched parameter shapes. Direct links replace or blend with the existing 7-token window.
No gold candidate boundaries, counts, lexical equality rules or external parser at inference.
Direct links condition source-source attention on the question and learn a relative-position preference.
"""
import math
import mlx.core as mx
import mlx.nn as nn
from meaning_gate_model import GateProbe
from scope_model import ScopeProbe

class RoomProbe(GateProbe):
    def __init__(self,mode,d=48):
        super().__init__('fixed',d);self.link_mode='hybrid';self.room_mode=mode
        self.link_q=nn.Linear(3*d,d);self.link_k=nn.Linear(2*d,d);self.link_v=nn.Linear(2*d,d)
        self.link_out=nn.Linear(2*d,d);self.relative=nn.Embedding(95,1)
        self.relative.weight=mx.zeros_like(self.relative.weight)
        self.router=nn.Linear(d,3);self.router.weight=mx.zeros_like(self.router.weight);self.router.bias=mx.zeros_like(self.router.bias)
    def focused(self,x,ij,valid,qmask,route=None,return_routes=False):
        f,z=ScopeProbe.focused(self,x,ij,valid,qmask)
        words=mx.any(x!=0,axis=-1);source=words&~qmask
        h,p,_,_,local=self.atom.features(x,qmask,words,anchor_mask=source,return_local=True)
        s0=local*source[:,:,None];near=[s0]
        for k in range(1,7):near.append(mx.concatenate([s0[:,k:],mx.zeros_like(s0[:,:k])],axis=1))
        window=self.source_key(nn.gelu(self.source_window(mx.concatenate(near,axis=-1))))
        if self.link_mode=='window':s=window
        else:
            # Source-source links are trainable and contextual, not a hard segment or positional rule.
            pp=mx.broadcast_to(p[:,None,:],h.shape);keys=mx.concatenate([h,local],axis=-1)
            ql=self.link_q(mx.concatenate([h,local,pp],axis=-1));kl=self.link_k(keys)
            n=h.shape[1];pos=mx.arange(n);rel=self.relative(pos[None,:]-pos[:,None]+47).squeeze(-1)
            scores=ql@kl.transpose(0,2,1)/math.sqrt(h.shape[-1])+rel[None,:,:]
            weights=mx.softmax(mx.where(source[:,None,:],scores,-1e9),axis=-1)
            linked=self.source_key(nn.gelu(self.link_out(mx.concatenate([local,weights@self.link_v(keys)],axis=-1))))
            s=linked if self.link_mode=='direct' else (window+linked)*.5
        w=mx.softmax(mx.where(qmask,self.predicate_weight(local).squeeze(-1),-1e9),axis=-1)
        question=(w[:,None,:]@local).squeeze(1)
        qp=self.predicate_key(question);qp=mx.broadcast_to(qp[:,None,:],s.shape)
        if self.room_mode=='shared':
            fs=self.compat_out(nn.gelu(self.compat(mx.concatenate([s,qp,s*qp],axis=-1)))).squeeze(-1)
            routing=mx.ones_like(self.router(question))/3.
        else:
            # Each room sees a disjoint 16-feature slice and a disjoint 16-unit
            # compatibility hidden layer. Same parameter tensors as shared control.
            d=s.shape[-1];assert d%3==0
            mask=(mx.arange(d)[None,:]//(d//3)==mx.arange(3)[:,None]).astype(s.dtype)
            sr=s[:,:,None,:]*mask[None,None,:,:];qr=qp[:,:,None,:]*mask[None,None,:,:]
            hidden=nn.gelu(self.compat(mx.concatenate([sr,qr,sr*qr],axis=-1)))*mask[None,None,:,:]
            room_logits=self.compat_out(hidden).squeeze(-1)
            if self.room_mode=='separate':
                assert route is not None
                routing=route
            else:
                # No oracle axes consumed by the learned router.
                routing=mx.softmax(self.router(question),axis=-1)
            fs=mx.sum(room_logits*routing[:,None,:],axis=-1)
        f=mx.where(source,fs,f)
        q=self.ref_q(local);k=self.ref_k(local)
        att=mx.softmax(mx.where(qmask[:,None,:],q@k.transpose(0,2,1)/math.sqrt(q.shape[-1]),-1e9),axis=-1)@self.ref_v(h)
        g=mx.broadcast_to(self.ref_global(p)[:,None,:],att.shape)
        e=f+self.ref_out(nn.gelu(self.ref_mix(mx.concatenate([q,att,g,q*att],axis=-1)))).squeeze(-1)
        return (mx.where(source,e,f),z,routing) if return_routes else (mx.where(source,e,f),z)

# Exactly the hard-negative + reader objective from the last Lab, no loop loss.
def objective(m,x,ij,v,q,y,slots,focus,read,annotated,route):
    f,z,routing=m.focused(x,ij,v,q,route if m.room_mode=='separate' else None,return_routes=True)
    mask=mx.any(x!=0,axis=-1);pos=mask&focus;neg=mask&~focus;pc=mx.sum(pos,axis=1)
    pl=mx.sum(nn.softplus(-f)*pos,axis=1)/mx.maximum(pc,1)
    top=mx.topk(mx.where(neg,f,-1e9),k=4,axis=1);ok=top>-1e8
    nl=mx.sum(nn.softplus(top)*ok,axis=1)/mx.maximum(mx.sum(ok,axis=1),1)
    safe=read|(~focus[:,:,None]&(mx.arange(z.shape[-1])[None,None,:]==1))
    ce=mx.logsumexp(z,axis=-1)-mx.logsumexp(mx.where(safe,z,-1e9),axis=-1)
    rl=mx.sum(ce*focus,axis=1)/mx.maximum(pc,1)
    aux=-mx.sum(route*mx.log(mx.maximum(routing,1e-8)),axis=-1)
    return mx.sum((pl+nl+rl+getattr(m,'route_loss_weight',0.)*aux)*annotated)/mx.maximum(mx.sum(annotated),1)
