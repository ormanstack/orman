"""Triple composition consistency, matching single-answer slots to ordered triple slots."""
import mlx.core as mx
from synthesis_loss import divergence
from focus_loss import baseline

def objective(m,x,ij,valid,qmask,target,slots,unused):
    z=m(x,ij,valid,qmask)
    target=target|((slots==0)[:,:,None]&(mx.arange(target.shape[-1])[None,None,:]==0))
    ce=mx.logsumexp(z,axis=-1)-mx.logsumexp(mx.where(target,z,-1e9),axis=-1)
    primary=mx.mean(mx.sum(ce*slots,axis=1)/mx.maximum(mx.sum(slots,axis=1),1))
    start=mx.argmax(qmask.astype(mx.int32),axis=1);eligible=valid&(ij[:,:,1]<start[:,None])
    cost=divergence(z[:4],z[4:],(eligible[:4]&eligible[4:])[:,None,:]);active=slots[:4]*slots[4:]
    primary=primary+.25*mx.mean(mx.sum(cost*active,axis=1)/mx.maximum(mx.sum(active,axis=1),1))
    terms=[]
    for off in (0,4):
        for i in range(3):
            common=eligible[off+i]&eligible[off+3]
            terms.append(divergence(z[off+i,0],z[off+3,i],common))
            terms.append(divergence(z[off+i,1],z[off+3,3],common))
    return primary+.25*mx.mean(mx.stack(terms))
