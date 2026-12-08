"""Question-conditioned source selection vs the verified night group head.
All arms instantiate the same modules and reader; U changes only the binary loss.
"""
import math
import mlx.core as mx
import mlx.nn as nn
from night_model import GoalProbe,objective as night_objective
from domain_model import weak_nll
from loop_model import loss as loop_loss

class ScopeProbe(GoalProbe):
    def __init__(self,atom,mode,d=48):
        super().__init__(atom,'B',d);self.scope_mode=mode
        self.scope_context=nn.Linear(d,d)
    def focused(self,x,ij,valid,qmask):
        if self.scope_mode=='B':return super().focused(x,ij,valid,qmask)
        words=mx.any(x!=0,axis=-1);source=words&~qmask
        h,p,w,_,local=self.atom.features(x,qmask,words,anchor_mask=source,return_local=True)
        b,n,d=h.shape;k=ij.shape[1];scale=math.sqrt(d)
        def gather(a):return mx.take_along_axis(h,mx.broadcast_to(a[:,:,None],(b,k,d)),axis=1)
        key=self.key(nn.gelu(self.span(mx.concatenate([gather(ij[:,:,0]),gather(ij[:,:,1])],axis=-1))))
        # Explicit learned interaction with the pooled question; no relation or target count supplied.
        f=self.focus_out(nn.gelu(self.focus_hidden(h+self.scope_context(h*p[:,None,:])))).squeeze(-1)
        v=self.atom.match(local);v=v/mx.sqrt(mx.sum(v*v,axis=-1,keepdims=True)+1e-6)
        anchor=mx.where(source[:,None,:],8*(v@v.transpose(0,2,1)),0.)
        shifts=[]
        for delta in range(-3,4):
            if delta<0:shifts.append(mx.concatenate([mx.zeros_like(anchor[:,:,:-delta]),anchor[:,:,:delta]],axis=2))
            elif delta>0:shifts.append(mx.concatenate([anchor[:,:,delta:],mx.zeros_like(anchor[:,:,:delta])],axis=2))
            else:shifts.append(anchor)
        align=mx.sum(mx.stack(shifts,axis=-1)*self.atom.offset_weights(h)[:,:,None,:],axis=-1)
        def span(a):return .5*(mx.take_along_axis(a,mx.broadcast_to(ij[:,None,:,0],(b,n,k)),axis=2)+mx.take_along_axis(a,mx.broadcast_to(ij[:,None,:,1],(b,n,k)),axis=2))
        z=self.read_query(h)@key.transpose(0,2,1)/scale+span(align)
        eligible=valid&(mx.arange(k)[None,:]!=0)
        return f,mx.where(eligible[:,None,:],z,-1e9)

def objective(m,x,ij,v,q,y,slots,focus,read,annotated):
    if m.scope_mode!='U':return night_objective(m,x,ij,v,q,y,slots,focus,read,annotated)
    base=loop_loss(m,x,ij,v,q,y,slots);f,z=m.focused(x,ij,v,q)
    mask=mx.any(x!=0,axis=-1);pos=mask&focus;neg=mask&~focus
    # Only selection loss changes: ordinary per-token BCE instead of balancing positives/negatives separately.
    fl=2*mx.sum(nn.softplus(-f)*pos+nn.softplus(f)*neg,axis=1)/mx.maximum(mx.sum(mask,axis=1),1)
    safe=read|(~focus[:,:,None]&(mx.arange(z.shape[-1])[None,None,:]==1))
    ce=mx.logsumexp(z,axis=-1)-mx.logsumexp(mx.where(safe,z,-1e9),axis=-1)
    rl=mx.sum(ce*focus,axis=1)/mx.maximum(mx.sum(focus,axis=1),1)
    result=base+mx.sum((fl+rl)*annotated)/mx.maximum(mx.sum(annotated),1)
    if m.weak_human:
        human=1-annotated;result=result+.5*mx.sum(weak_nll(f,z,q,y,slots)*human)/mx.maximum(mx.sum(human),1)
    return result
