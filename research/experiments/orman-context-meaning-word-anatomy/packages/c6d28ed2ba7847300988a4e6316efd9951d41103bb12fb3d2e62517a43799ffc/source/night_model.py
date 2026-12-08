"""Night-only extensions; legacy domain controls unchanged.
B learns anchors anywhere in the input; no inferred group switch or hard parser.
Weak human ordered-anchor marginal uses a dynamic program for >2 answers.
"""
import mlx.core as mx
import mlx.nn as nn
from domain_model import GoalProbe,objective as old_objective,weak_nll
from loop_model import loss as loop_loss

def weak_many(f,z,q,y,slots):
    # Ordered distinct anchor indices. Rows with too few question tokens cannot
    # express their gold sequence with this head; they receive only loop loss.
    logz=mx.logsumexp(z,axis=-1);n=mx.sum(slots,axis=1).astype(mx.int32)-1
    none=-mx.sum(nn.softplus(f)*q,axis=1)
    pos=mx.arange(f.shape[1]);earlier=pos[:,None]<pos[None,:]
    dp=mx.full(f.shape,-1e9);marg=mx.zeros_like(n).astype(mx.float32)
    for j in range(y.shape[1]-1):
        read=mx.logsumexp(mx.where(y[:,j,None,:],z,-1e9),axis=-1)-logz
        score=mx.where(q,f+read,-1e9)
        dp=score if j==0 else score+mx.logsumexp(mx.where(earlier[None,:,:],dp[:,:,None],-1e9),axis=1)
        marg=mx.where(n==j+1,mx.logsumexp(dp,axis=1),marg)
    eligible=(n>0)&(n<=mx.sum(q,axis=1));return mx.where(eligible,-(none+marg)/mx.maximum(n,1),0.),eligible

def objective(m,x,ij,v,q,y,slots,focus,read,annotated):
    if m.goal_mode!='B' and y.shape[1]<=3:return old_objective(m,x,ij,v,q,y,slots,focus,read,annotated)
    base=loop_loss(m,x,ij,v,q,y,slots)
    if m.goal_mode=='P':return base
    f,z=m.focused(x,ij,v,q);mask=mx.any(x!=0,axis=-1) if m.goal_mode=='B' else q
    pos=mask&focus;neg=mask&~focus
    fl=mx.sum(nn.softplus(-f)*pos,axis=1)/mx.maximum(mx.sum(pos,axis=1),1)+mx.sum(nn.softplus(f)*neg,axis=1)/mx.maximum(mx.sum(neg,axis=1),1)
    safe=read|(~focus[:,:,None]&(mx.arange(z.shape[-1])[None,None,:]==1))
    ce=mx.logsumexp(z,axis=-1)-mx.logsumexp(mx.where(safe,z,-1e9),axis=-1)
    rl=mx.sum(ce*focus,axis=1)/mx.maximum(mx.sum(focus,axis=1),1)
    result=base+mx.sum((fl+rl)*annotated)/mx.maximum(mx.sum(annotated),1)
    if m.weak_human:
        human=1-annotated
        if y.shape[1]<=3:result=result+.5*mx.sum(weak_nll(f,z,q,y,slots)*human)/mx.maximum(mx.sum(human),1)
        else:
            loss,eligible=weak_many(f,z,q,y,slots);human=human*eligible
            result=result+.5*mx.sum(loss*human)/mx.maximum(mx.sum(human),1)
    return result
