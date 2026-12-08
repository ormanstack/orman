"""Learned agreement of answer distributions across single/composed questions.
No annotations, split questions, or target count are supplied at inference.
"""
import mlx.core as mx
from focus_loss import baseline

def divergence(a,b,common):
    a=mx.where(common,a,-1e9);b=mx.where(common,b,-1e9)
    a=a-mx.logsumexp(a,axis=-1,keepdims=True);b=b-mx.logsumexp(b,axis=-1,keepdims=True)
    return .5*mx.sum((mx.exp(a)-mx.exp(b))*(a-b),axis=-1)

def objective(m,x,ij,valid,qmask,target,slots,unused,paraphrase=False,composition=False):
    z=m(x,ij,valid,qmask)
    target=target|((slots==0)[:,:,None]&(mx.arange(target.shape[-1])[None,None,:]==0))
    ce=mx.logsumexp(z,axis=-1)-mx.logsumexp(mx.where(target,z,-1e9),axis=-1)
    primary=mx.mean(mx.sum(ce*slots,axis=1)/mx.maximum(mx.sum(slots,axis=1),1))
    start=mx.argmax(qmask.astype(mx.int32),axis=1)
    eligible=valid&(ij[:,:,1]<start[:,None])
    if paraphrase:
        cost=divergence(z[:4],z[4:],(eligible[:4]&eligible[4:])[:,None,:]);active=slots[:4]*slots[4:]
        primary=primary+.25*mx.mean(mx.sum(cost*active,axis=1)/mx.maximum(mx.sum(active,axis=1),1))
    if composition:
        # Each half: A, B, AB, BA. The matching answer's slot index changes with question order.
        # Also align the first STOP (single slot 1, composed slot 2).
        terms=[]
        for offset in (0,4):
            for l,ls,r,rs in ((0,0,2,0),(1,0,2,1),(1,0,3,0),(0,0,3,1),(0,1,2,2),(1,1,3,2)):
                i=offset+l;j=offset+r
                terms.append(divergence(z[i,ls],z[j,rs],eligible[i]&eligible[j]))
        primary=primary+.25*mx.mean(mx.stack(terms))
    return primary
