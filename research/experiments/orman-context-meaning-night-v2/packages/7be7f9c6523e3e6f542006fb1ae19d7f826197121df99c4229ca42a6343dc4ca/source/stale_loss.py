"""Penalty for explicitly invalidated source spans only. No labels or mask at inference."""
import mlx.core as mx
from transfer_model import natural_loss

def baseline(m,x,ij,valid,qmask,target,slots,stale):
 return natural_loss(m,x,ij,valid,qmask,target,slots)

def objective(m,x,ij,valid,qmask,target,slots,stale):
 z=m(x,ij,valid,qmask)
 target=target|((slots==0)[:,:,None]&(mx.arange(target.shape[-1])[None,None,:]==0))
 lse=mx.logsumexp(z,axis=-1)
 ce=lse-mx.logsumexp(mx.where(target,z,-1e9),axis=-1)
 primary=mx.mean(mx.sum(ce*slots,axis=1)/mx.maximum(mx.sum(slots,axis=1),1))
 # Stable -log(1-P(stale)); apply to answer slots, not STOP or unused slots.
 active=(slots>0)&~target[:,:,0]&mx.any(stale,axis=-1)[:,None]
 penalty=lse-mx.logsumexp(mx.where(stale[:,None,:],-1e9,z),axis=-1)
 aux=mx.mean(mx.sum(mx.where(active,penalty,0.),axis=1)/mx.maximum(mx.sum(active,axis=1),1))
 return primary+.5*aux
