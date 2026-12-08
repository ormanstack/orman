"""Independent causal character transformer, trained only on this lab's data."""
import hashlib, math
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import numpy as np

class Block(nn.Module):
    def __init__(self,d,heads):
        super().__init__();self.heads=heads;self.norm1=nn.LayerNorm(d);self.norm2=nn.LayerNorm(d)
        self.qkv=nn.Linear(d,3*d);self.out=nn.Linear(d,d);self.ff1=nn.Linear(d,2*d);self.ff2=nn.Linear(2*d,d)
    def __call__(self,x,mask):
        b,t,d=x.shape;h=self.heads;k=d//h
        q,v1,v=mx.split(self.qkv(self.norm1(x)),3,axis=-1)
        def heads(z):return z.reshape(b,t,h,k).transpose(0,2,1,3)
        q,key,v=heads(q),heads(v1),heads(v)
        z=mx.softmax((q@key.transpose(0,1,3,2))/math.sqrt(k)+mask,axis=-1)@v
        x=x+self.out(z.transpose(0,2,1,3).reshape(b,t,d))
        return x+self.ff2(nn.gelu(self.ff1(self.norm2(x))))

class Model(nn.Module):
    def __init__(self,vocab,context,d,heads):
        super().__init__();self.emb=nn.Embedding(vocab,d);self.pos=nn.Embedding(context,d)
        self.blocks=[Block(d,heads),Block(d,heads)];self.norm=nn.LayerNorm(d);self.decision=nn.Linear(d,16)
    def __call__(self,x,lengths,bidirectional=False):
        t=x.shape[1];p=mx.arange(t)
        valid=p[None,None,None,:]<lengths[:,None,None,None]
        if not bidirectional:valid=valid & (p[:,None]>=p[None,:])[None,None,:,:]
        mask=mx.where(valid,0.,-1e9)
        h=self.emb(x)+self.pos(p)[None,:,:]
        for block in self.blocks:h=block(h,mask)
        h=self.norm(h);return self.decision(h[mx.arange(x.shape[0]),lengths-1]).reshape(x.shape[0],4,4)

def losses(model,x,lengths,y,bidirectional):
    logits=model(x,lengths,bidirectional)
    return nn.losses.cross_entropy(logits.reshape(-1,4),y.reshape(-1),reduction='mean')

def signature(model):
    params=tree_flatten(model.parameters());mx.eval(model.parameters());h=hashlib.sha256();count=0
    for name,a in sorted(params):
        ar=np.array(a);count+=ar.size;h.update(name.encode());h.update(str(ar.shape).encode());h.update(ar.tobytes())
    return count,h.hexdigest()
