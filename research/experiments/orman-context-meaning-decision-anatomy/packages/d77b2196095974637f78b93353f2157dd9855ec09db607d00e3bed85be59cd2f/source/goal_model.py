"""P control, F/G explicit question-token detector + shared focused reader.
No fixed entity list, no gold count. STOP is exhaustion of positive detector decisions.
"""
import math
import mlx.core as mx
import mlx.nn as nn
from loop_model import LoopProbe

class GoalProbe(LoopProbe):
    def __init__(self,atom,mode,d=48):
        super().__init__(atom,'P',d);self.goal_mode=mode
        self.focus_hidden=nn.Linear(d,d);self.focus_out=nn.Linear(d,1)
        self.read_query=nn.Linear(d,d)
    def focused(self,x,ij,valid,qmask):
        words=mx.any(x!=0,axis=-1);source=words&~qmask
        h,p,w,_,local=self.atom.features(x,qmask,words,anchor_mask=source,return_local=True)
        b,n,d=h.shape;k=ij.shape[1];scale=math.sqrt(d)
        def gather(a):return mx.take_along_axis(h,mx.broadcast_to(a[:,:,None],(b,k,d)),axis=1)
        key=self.key(nn.gelu(self.span(mx.concatenate([gather(ij[:,:,0]),gather(ij[:,:,1])],axis=-1))))
        focus=self.focus_out(nn.gelu(self.focus_hidden(local if self.goal_mode=='F' else h))).squeeze(-1)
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
        return focus,mx.where(eligible[:,None,:],z,-1e9)

def objective(m,x,ij,v,q,y,slots,focus,read,annotated):
    from loop_model import loss
    base=loss(m,x,ij,v,q,y,slots)
    if m.goal_mode=='P':return base
    f,z=m.focused(x,ij,v,q)
    # Balanced binary loss, then marginal CE of source at the labelled query position.
    pos=q&focus;neg=q&~focus
    fl=mx.sum(nn.softplus(-f)*pos,axis=1)/mx.maximum(mx.sum(pos,axis=1),1)+mx.sum(nn.softplus(f)*neg,axis=1)/mx.maximum(mx.sum(neg,axis=1),1)
    safe=read|(~focus[:,:,None]&(mx.arange(z.shape[-1])[None,None,:]==1))
    ce=mx.logsumexp(z,axis=-1)-mx.logsumexp(mx.where(safe,z,-1e9),axis=-1)
    rl=mx.sum(ce*focus,axis=1)/mx.maximum(mx.sum(focus,axis=1),1)
    return base+mx.sum((fl+rl)*annotated)/mx.maximum(mx.sum(annotated),1)
