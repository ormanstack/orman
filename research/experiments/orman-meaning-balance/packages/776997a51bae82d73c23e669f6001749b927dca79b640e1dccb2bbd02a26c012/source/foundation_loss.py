import mlx.core as mx
import mlx.nn as nn
from loop_model import loss as loop_loss

def objective(m,x,ij,v,q,y,slots,focus,read,annotated):
    f,z=m.focused(x,ij,v,q)
    words=mx.any(x!=0,axis=-1)
    mask=words
    pos=mask&focus;neg=mask&~focus
    pc=mx.sum(pos,axis=1);nc=mx.sum(neg,axis=1)
    pl=mx.sum(nn.softplus(-f)*pos,axis=1)/mx.maximum(pc,1)
    if m.loss_kind=='original':
        nl=mx.sum(nn.softplus(f)*neg,axis=1)/mx.maximum(nc,1)
    else:
        nf=mx.where(neg,f,-1e9);top=mx.topk(nf,k=4,axis=1);valid=top>-1e8
        nl=mx.sum(nn.softplus(top)*valid,axis=1)/mx.maximum(mx.sum(valid,axis=1),1)
    fl=pl+nl
    if m.use_margin:
        lo=mx.min(mx.where(pos,f,1e9),axis=1);hi=mx.max(mx.where(neg,f,-1e9),axis=1)
        fl=fl+.5*mx.where((pc>0)&(nc>0),nn.softplus(1-lo)+nn.softplus(1+hi),0.)
    safe=read|(~focus[:,:,None]&(mx.arange(z.shape[-1])[None,None,:]==1))
    ce=mx.logsumexp(z,axis=-1)-mx.logsumexp(mx.where(safe,z,-1e9),axis=-1)
    rl=mx.sum(ce*focus,axis=1)/mx.maximum(pc,1)
    base=loop_loss(m,x,ij,v,q,y,slots) if m.use_loop else mx.array(0.)
    return base+mx.sum((fl+rl)*annotated)/mx.maximum(mx.sum(annotated),1)
