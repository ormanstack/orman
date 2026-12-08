"""Weak human supervision: marginalize over ordered one/two question-token anchors.
No human gold focus positions, no target-derived inference, no parser.
"""
import mlx.core as mx
import mlx.nn as nn
from goal_model import GoalProbe
from loop_model import loss as loop_loss


def weak_nll(f,z,q,y,slots):
    # Probability of exactly the requested ordered sequence under independent
    # Bernoulli focus choices and conditional source distributions.
    # Enumerating the ordered pair costs O(W^2), training only, max 2 targets.
    log_z=mx.logsumexp(z,axis=-1)
    def read_log(j):
        return mx.logsumexp(mx.where(y[:,j,None,:],z,-1e9),axis=-1)-log_z
    none=-mx.sum(nn.softplus(f)*q,axis=1)
    first=f+read_log(0);second=f+read_log(1)
    one=mx.logsumexp(mx.where(q,first,-1e9),axis=1)
    pos=mx.arange(f.shape[1]);ok=q[:,:,None]&q[:,None,:]&(pos[:,None]<pos[None,:])[None,:,:]
    two=mx.logsumexp(mx.where(ok,first[:,:,None]+second[:,None,:],-1e9).reshape(f.shape[0],-1),axis=1)
    n=mx.sum(slots,axis=1)-1
    ll=none+mx.where(n==1,one,mx.where(n==2,two,0.))
    return -ll/mx.maximum(n,1)


def objective(m,x,ij,v,q,y,slots,focus,read,annotated):
    base=loop_loss(m,x,ij,v,q,y,slots)
    if m.goal_mode=='P':return base
    f,z=m.focused(x,ij,v,q)
    pos=q&focus;neg=q&~focus
    fl=mx.sum(nn.softplus(-f)*pos,axis=1)/mx.maximum(mx.sum(pos,axis=1),1)+mx.sum(nn.softplus(f)*neg,axis=1)/mx.maximum(mx.sum(neg,axis=1),1)
    safe=read|(~focus[:,:,None]&(mx.arange(z.shape[-1])[None,None,:]==1))
    ce=mx.logsumexp(z,axis=-1)-mx.logsumexp(mx.where(safe,z,-1e9),axis=-1)
    rl=mx.sum(ce*focus,axis=1)/mx.maximum(mx.sum(focus,axis=1),1)
    result=base+mx.sum((fl+rl)*annotated)/mx.maximum(mx.sum(annotated),1)
    if m.weak_human:
        human=1-annotated
        result=result+.5*mx.sum(weak_nll(f,z,q,y,slots)*human)/mx.maximum(mx.sum(human),1)
    return result
