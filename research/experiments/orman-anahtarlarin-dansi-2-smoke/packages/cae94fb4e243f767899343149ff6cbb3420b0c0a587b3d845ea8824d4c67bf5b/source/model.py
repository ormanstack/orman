import mlx.core as mx
import mlx.nn as nn
import numpy as np
import math,hashlib
from mlx.utils import tree_flatten

class Block(nn.Module):
    def __init__(self,d=48,h=4):
        super().__init__();self.h=h;self.n1=nn.LayerNorm(d);self.n2=nn.LayerNorm(d);self.qkv=nn.Linear(d,3*d);self.o=nn.Linear(d,d);self.a=nn.Linear(d,2*d);self.b=nn.Linear(2*d,d)
    def __call__(self,x,mask):
        b,t,d=x.shape;h=self.h;k=d//h
        q,key,v=mx.split(self.qkv(self.n1(x)),3,axis=-1)
        def heads(z):return z.reshape(b,t,h,k).transpose(0,2,1,3)
        q,key,v=map(heads,(q,key,v));z=mx.softmax(q@key.transpose(0,1,3,2)/math.sqrt(k)+mask,axis=-1)@v
        x=x+self.o(z.transpose(0,2,1,3).reshape(b,t,d));return x+self.b(nn.gelu(self.a(self.n2(x))))

class Core(nn.Module):
    def __init__(self,d=48):
        super().__init__();self.blocks=[Block(d),Block(d)];self.norm=nn.LayerNorm(d)
    def __call__(self,h,valid):
        mask=mx.where(valid[:,None,None,:],0.,-1e9)
        for b in self.blocks:h=b(h,mask)
        return self.norm(h)

class Adapter(nn.Module):
    def __init__(self,d=48):
        super().__init__();self.kind=nn.Embedding(5,d);self.shape=nn.Embedding(7,d)
    def __call__(self,x,s):
        # Fixed sinusoidal positions, including positions unseen in training.
        p=mx.arange(x.shape[1],dtype=mx.float32)[:,None];f=mx.exp(-math.log(10000.)*mx.arange(0,48,2,dtype=mx.float32)/48.)[None,:];pos=mx.concatenate([mx.sin(p*f),mx.cos(p*f)],axis=-1)
        return self.kind(x)+self.shape(s)+pos[None,:,:]

class Head(nn.Module):
    def __init__(self,d=48):
        super().__init__();self.match1=nn.Linear(3*d,48);self.match2=nn.Linear(48,1);self.none1=nn.Linear(2*d,48);self.none2=nn.Linear(48,1)
    def __call__(self,h,t,c):
        def pool(mask):
            w=mask.astype(h.dtype);return mx.sum(h*w[:,:,None],axis=1)/mx.maximum(mx.sum(w,axis=1,keepdims=True),1)
        q=pool(t);a=pool(c[:,0]);b=pool(c[:,1]);
        def match(v,other):return self.match2(nn.gelu(self.match1(mx.concatenate([q,v,other],axis=-1))))
        return mx.concatenate([match(a,b),match(b,a),self.none2(nn.gelu(self.none1(mx.concatenate([q,a+b],axis=-1))))],axis=-1)

class Model(nn.Module):
    def __init__(self):
        super().__init__();self.core=Core();self.adapter=Adapter();self.head=Head()
    def __call__(self,x,s,t,c):return self.head(self.core(self.adapter(x,s),x!=0),t,c)

def signature(module):
    mx.eval(module.parameters());h=hashlib.sha256();n=0
    for k,v in sorted(tree_flatten(module.parameters())):
        a=np.asarray(v);n+=a.size;h.update(k.encode());h.update(a.tobytes())
    return n,h.hexdigest()
