"""Symmetric source-span distribution agreement for paired questions."""
import mlx.core as mx
from focus_loss import baseline

def objective(m,x,ij,valid,qmask,target,slots,unused):
    z=m(x,ij,valid,qmask)
    target=target|((slots==0)[:,:,None]&(mx.arange(target.shape[-1])[None,None,:]==0))
    ce=mx.logsumexp(z,axis=-1)-mx.logsumexp(mx.where(target,z,-1e9),axis=-1)
    primary=mx.mean(mx.sum(ce*slots,axis=1)/mx.maximum(mx.sum(slots,axis=1),1))
    # Only source candidates and STOP have identical indices across the paraphrase pair.
    start=mx.argmax(qmask.astype(mx.int32),axis=1)
    eligible=valid&(ij[:,:,1]<start[:,None]);half=x.shape[0]//2
    common=eligible[:half]&eligible[half:]
    a=mx.where(common[:,None,:],z[:half],-1e9);b=mx.where(common[:,None,:],z[half:],-1e9)
    a=a-mx.logsumexp(a,axis=-1,keepdims=True);b=b-mx.logsumexp(b,axis=-1,keepdims=True)
    # Symmetric KL, bounded below by zero in exact arithmetic; both branches receive gradients.
    cost=.5*mx.sum((mx.exp(a)-mx.exp(b))*(a-b),axis=-1)
    active=slots[:half]*slots[half:]
    return primary+.25*mx.mean(mx.sum(cost*active,axis=1)/mx.maximum(mx.sum(active,axis=1),1))
