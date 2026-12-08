"""Auxiliary slot-to-question focus, no annotations at inference."""
import mlx.core as mx
from transfer_model import natural_loss
def objective(m,x,ij,valid,qmask,target,slots,focus):
    z,logatt=m(x,ij,valid,qmask,return_focus=True)
    target=target|((slots==0)[:,:,None]&(mx.arange(target.shape[-1])[None,None,:]==0))
    ce=mx.logsumexp(z,axis=-1)-mx.logsumexp(mx.where(target,z,-1e9),axis=-1)
    primary=mx.mean(mx.sum(ce*slots,axis=1)/mx.maximum(mx.sum(slots,axis=1),1))
    active=mx.any(focus,axis=-1)
    safe=focus|((~active)[:,:,None]&qmask[:,None,:])
    cost=-mx.logsumexp(mx.where(safe,logatt,-1e9),axis=-1)
    aux=mx.mean(mx.sum(mx.where(active,cost,0.),axis=1)/mx.maximum(mx.sum(active,axis=1),1))
    return primary+.5*aux
def baseline(m,x,ij,valid,qmask,target,slots,focus):
    return natural_loss(m,x,ij,valid,qmask,target,slots)
