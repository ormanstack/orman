"""Both arms share exactly the same trainable shape; only query pooling changes."""
import math
import mlx.core as mx
import mlx.nn as nn
from model import Core
class Atom(nn.Module):
    def __init__(self,arm,d=48):
        super().__init__();self.arm=arm;self.core=Core(d);self.q=nn.Linear(d,d);self.k=nn.Linear(d,d)
    def __call__(self,x,qmask,mask):
        h,p,_=self.core(x)
        if self.arm=='B':p=mx.sum(h*qmask[:,:,None],axis=1)/mx.maximum(mx.sum(qmask,axis=1,keepdims=True),1)
        logits=mx.sum(self.k(h)*self.q(p)[:,None,:],axis=-1)/math.sqrt(h.shape[-1])
        return mx.where(mask,logits,-1e9)
def objective(model,x,qmask,mask,y):
    logits=model(x,qmask,mask)
    return mx.mean(mx.logsumexp(logits,axis=-1)-mx.logsumexp(mx.where(y,logits,-1e9),axis=-1))
