"""Same bidirectional encoder; pooled sentence head vs shared mention head.
Mention head is given the controlled format's whitespace boundaries, NOT case/role labels.
"""
import hashlib,math
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import numpy as np
class Block(nn.Module):
    def __init__(self,d,heads):
        super().__init__();self.heads=heads;self.norm1=nn.LayerNorm(d);self.norm2=nn.LayerNorm(d);self.qkv=nn.Linear(d,3*d);self.out=nn.Linear(d,d);self.ff1=nn.Linear(d,2*d);self.ff2=nn.Linear(2*d,d)
    def __call__(self,x,mask):
        b,t,d=x.shape;h=self.heads;k=d//h
        q,key,v=mx.split(self.qkv(self.norm1(x)),3,axis=-1)
        def heads(z):return z.reshape(b,t,h,k).transpose(0,2,1,3)
        q,key,v=heads(q),heads(key),heads(v)
        z=mx.softmax((q@key.transpose(0,1,3,2))/math.sqrt(k)+mask,axis=-1)@v
        x=x+self.out(z.transpose(0,2,1,3).reshape(b,t,d));return x+self.ff2(nn.gelu(self.ff1(self.norm2(x))))
class Model(nn.Module):
    def __init__(self,vocab,context,d,heads,space):
        super().__init__();self.emb=nn.Embedding(vocab,d);self.pos=nn.Embedding(context,d);self.blocks=[Block(d,heads),Block(d,heads)];self.norm=nn.LayerNorm(d);self.decision=nn.Linear(d,9);self.shared=nn.Linear(d,3);self.space=space
    def __call__(self,x,lengths,mode):
        t=x.shape[1];p=mx.arange(t);valid=p[None,:]<lengths[:,None];word=mx.cumsum((x==self.space).astype(mx.int32),axis=1)
        # Only whitespace boundaries are known, not suffixes, identities, or roles.
        local=mode in ('local_abs','local_rel');relative=mode in ('global_rel','local_rel')
        allowed=valid[:,None,None,:]
        if local:allowed=allowed & (word[:,None,:,None]==word[:,None,None,:]) & ((x>=4)&(x!=self.space))[:,None,None,:]
        # Padded queries may have no allowed key: use finite mask and exclude them from pooling.
        mask=mx.where(allowed,0.,-1e9)
        if relative:
            starts=mx.where(x==self.space,p[None,:]+1,0)
            start=mx.max(mx.where((p[None,:]<=p[:,None])[None,:,:],starts[:,None,:],0),axis=-1)
            pos=mx.maximum(p[None,:]-start,0)
            # First word starts after BOS; others after a whitespace token.
            pos=mx.where(word==0,mx.maximum(pos-1,0),pos)
        else:pos=p[None,:]
        h=self.emb(x)+self.pos(pos)
        for block in self.blocks:h=block(h,mask)
        h=self.norm(h);valid=(x>=4)&(x!=self.space)
        weights=((word[:,None,:]==mx.arange(3)[None,:,None])&valid[:,None,:]).astype(h.dtype)
        pooled=(weights@h)/mx.maximum(mx.sum(weights,axis=-1,keepdims=True),1.)
        return self.shared(pooled).transpose(0,2,1)
def losses(model,x,l,y,mode):
    return nn.losses.cross_entropy(model(x,l,mode).reshape(-1,3),y.reshape(-1),reduction='mean')
def signature(model):
    params=tree_flatten(model.parameters());mx.eval(model.parameters());h=hashlib.sha256();n=0
    for name,a in sorted(params):
        ar=np.array(a);n+=ar.size;h.update(name.encode());h.update(str(ar.shape).encode());h.update(ar.tobytes())
    return n,h.hexdigest()
