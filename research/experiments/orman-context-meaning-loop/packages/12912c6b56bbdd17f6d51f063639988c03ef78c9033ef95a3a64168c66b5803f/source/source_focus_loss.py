"""Marginal start/end supervision from existing span labels only."""
import mlx.core as mx
from transfer_model import natural_loss

def baseline(m,x,ij,valid,qmask,target,slots,stale):
    return natural_loss(m,x,ij,valid,qmask,target,slots)

def objective(m,x,ij,valid,qmask,target,slots,stale):
    z=m(x,ij,valid,qmask)
    ids=mx.arange(target.shape[-1])[None,None,:]
    safe=target|((slots==0)[:,:,None]&(ids==0))
    lse=mx.logsumexp(z,axis=-1)
    ce=lse-mx.logsumexp(mx.where(safe,z,-1e9),axis=-1)
    primary=mx.mean(mx.sum(ce*slots,axis=1)/mx.maximum(mx.sum(slots,axis=1),1))
    active=(slots>0)&~safe[:,:,0]
    costs=[]
    for edge in (0,1):
        one=(ij[:,:,edge,None]==mx.arange(x.shape[1])[None,None,:]).astype(mx.float32)
        good=(target.astype(mx.float32)@one)>0
        match=(good.astype(mx.float32)@one.transpose(0,2,1))>0
        match=match & valid[:,None,:] & (ids!=0)
        match=match|((~active)[:,:,None]&(ids==0))
        per=lse-mx.logsumexp(mx.where(match,z,-1e9),axis=-1)
        costs.append(mx.mean(mx.sum(mx.where(active,per,0.),axis=1)/mx.maximum(mx.sum(active,axis=1),1)))
    return primary+.25*(costs[0]+costs[1])
