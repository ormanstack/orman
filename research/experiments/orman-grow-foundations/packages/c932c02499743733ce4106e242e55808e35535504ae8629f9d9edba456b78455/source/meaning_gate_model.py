"""Same 7-slot source window and same parameter initialization; only boundary treatment varies.
Local gates multiply across adjacent transitions. No oracle boundaries enter real arms.
The shared contextual reader and residual can bypass the window: this is a local-channel intervention, not a global attention mask.
"""
import math
import mlx.core as mx
import mlx.nn as nn
from scale_model import ScaleProbe
from scope_model import ScopeProbe

class GateProbe(ScaleProbe):
    def __init__(self,mode,d=48):
        super().__init__(False);self.mode=mode;self.source_window=nn.Linear(7*d,d)
        self.edge_hidden=nn.Linear(2*d+2,d);self.edge_out=nn.Linear(d,1)
        self.edge_out.bias=mx.full((1,),2.)
    def boundary(self,local,marks):
        nxt=mx.concatenate([local[:,1:],mx.zeros_like(local[:,:1])],axis=1)
        return mx.sigmoid(self.edge_out(nn.gelu(self.edge_hidden(mx.concatenate([local,nxt,marks],axis=-1)))).squeeze(-1))
    def focused(self,x,ij,valid,qmask,marks,oracle,return_gates=False):
        f,z=ScopeProbe.focused(self,x,ij,valid,qmask)
        words=mx.any(x!=0,axis=-1);source=words&~qmask
        h,p,_,_,local=self.atom.features(x,qmask,words,anchor_mask=source,return_local=True)
        gates=self.boundary(local,marks)
        if self.mode=='fixed':edge=mx.ones_like(gates)
        elif self.mode=='punct':edge=1.-marks[:,:,0]
        elif self.mode=='oracle':edge=1.-oracle
        else:edge=gates
        s0=local*source[:,:,None];near=[s0];weight=mx.ones_like(gates)
        def shift(t,k):return mx.concatenate([t[:,k:],mx.zeros_like(t[:,:k])],axis=1) if k else t
        for k in range(1,7):
            weight=weight*shift(edge,k-1)
            near.append(shift(s0,k)*weight[:,:,None])
        s=self.source_key(nn.gelu(self.source_window(mx.concatenate(near,axis=-1))))
        w=mx.softmax(mx.where(qmask,self.predicate_weight(local).squeeze(-1),-1e9),axis=-1)
        qp=self.predicate_key((w[:,None,:]@local).squeeze(1));qp=mx.broadcast_to(qp[:,None,:],s.shape)
        fs=self.compat_out(nn.gelu(self.compat(mx.concatenate([s,qp,s*qp],axis=-1)))).squeeze(-1)
        f=mx.where(source,fs,f)
        # Preserve the previous selector's residual; identical in each arm.
        q=self.ref_q(local);k=self.ref_k(local)
        att=mx.softmax(mx.where(qmask[:,None,:],q@k.transpose(0,2,1)/math.sqrt(q.shape[-1]),-1e9),axis=-1)@self.ref_v(h)
        g=mx.broadcast_to(self.ref_global(p)[:,None,:],att.shape)
        e=f+self.ref_out(nn.gelu(self.ref_mix(mx.concatenate([q,att,g,q*att],axis=-1)))).squeeze(-1)
        f=mx.where(source,e,f)
        return (f,z,gates) if return_gates else (f,z)

def objective(m,x,ij,v,q,y,slots,focus,read,annotated,marks,oracle):
    f,z=m.focused(x,ij,v,q,marks,oracle)
    mask=mx.any(x!=0,axis=-1);pos=mask&focus;neg=mask&~focus;pc=mx.sum(pos,axis=1)
    pl=mx.sum(nn.softplus(-f)*pos,axis=1)/mx.maximum(pc,1)
    top=mx.topk(mx.where(neg,f,-1e9),k=4,axis=1);ok=top>-1e8
    nl=mx.sum(nn.softplus(top)*ok,axis=1)/mx.maximum(mx.sum(ok,axis=1),1)
    safe=read|(~focus[:,:,None]&(mx.arange(z.shape[-1])[None,None,:]==1))
    ce=mx.logsumexp(z,axis=-1)-mx.logsumexp(mx.where(safe,z,-1e9),axis=-1)
    rl=mx.sum(ce*focus,axis=1)/mx.maximum(pc,1)
    return mx.sum((pl+nl+rl)*annotated)/mx.maximum(mx.sum(annotated),1)
