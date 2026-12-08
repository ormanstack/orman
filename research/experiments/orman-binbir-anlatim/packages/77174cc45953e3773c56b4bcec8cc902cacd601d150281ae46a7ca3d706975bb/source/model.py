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
        self.blocks=[Block(d,heads),Block(d,heads)];self.norm=nn.LayerNorm(d);self.decision=nn.Linear(d,2)
    def __call__(self,x,lengths,language=False):
        t=x.shape[1];p=mx.arange(t);mask=mx.where(p[:,None]>=p[None,:],0.,-1e9)
        h=self.emb(x)+self.pos(p)[None,:,:]
        for block in self.blocks:h=block(h,mask)
        h=self.norm(h);d=self.decision(h[mx.arange(x.shape[0]),lengths-1])
        return d,self.emb.as_linear(h[:,:-1]) if language else None

def losses(model,x,lengths,y,language):
    logits,lm=model(x,lengths,language)
    dc=nn.losses.cross_entropy(logits,y,reduction='mean')
    if not language:return dc,mx.array(0.)
    valid=mx.arange(x.shape[1]-1)[None,:]<(lengths[:,None]-1)
    ce=nn.losses.cross_entropy(lm,x[:,1:],reduction='none')
    return dc,mx.sum(ce*valid)/mx.sum(valid)

def signature(model):
    params=tree_flatten(model.parameters());mx.eval(model.parameters());h=hashlib.sha256();count=0
    for name,a in sorted(params):
        ar=np.array(a);count+=ar.size;h.update(name.encode());h.update(str(ar.shape).encode());h.update(ar.tobytes())
    return count,h.hexdigest()
