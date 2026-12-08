import math,hashlib
import numpy as np
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from bank import W,C,VOC
class Block(nn.Module):
 def __init__(self,d=48):
  super().__init__();self.n1=nn.LayerNorm(d);self.n2=nn.LayerNorm(d);self.qkv=nn.Linear(d,3*d);self.out=nn.Linear(d,d);self.a=nn.Linear(d,2*d);self.b=nn.Linear(2*d,d)
 def __call__(self,x,valid):
  b,t,d=x.shape;k=d//4;q,k1,v=mx.split(self.qkv(self.n1(x)),3,axis=-1)
  def h(z):return z.reshape(b,t,4,k).transpose(0,2,1,3)
  q,k1,v=map(h,(q,k1,v));mask=mx.where(valid[:,None,None,:],0.,-1e9)
  z=mx.softmax(q@k1.transpose(0,1,3,2)/math.sqrt(k)+mask,axis=-1)@v
  x=x+self.out(z.transpose(0,2,1,3).reshape(b,t,d));return x+self.b(nn.gelu(self.a(self.n2(x))))
class Core(nn.Module):
 def __init__(self,d=48):
  super().__init__();self.emb=nn.Embedding(max(VOC.values())+1,d);self.cpos=nn.Embedding(C,d);self.wpos=nn.Embedding(W,d);self.charblock=Block(d);self.blocks=[Block(d),Block(d)];self.norm=nn.LayerNorm(d)
 def __call__(self,x,return_local=False):
  b,w,c=x.shape;chars=x!=0;valid=mx.any(chars,axis=-1);h=self.emb(x)+self.cpos(mx.arange(c))[None,None,:,:]
  h=self.charblock(h.reshape(b*w,c,-1),chars.reshape(b*w,c)).reshape(b,w,c,-1)
  h=mx.sum(h*chars[:,:,:,None],axis=2)/mx.maximum(mx.sum(chars,axis=2,keepdims=True),1)
  h=h+self.wpos(mx.arange(w))[None,:,:];local=h
  for block in self.blocks:h=block(h,valid)
  h=self.norm(h);p=mx.sum(h*valid[:,:,None],axis=1)/mx.maximum(mx.sum(valid,axis=1,keepdims=True),1)
  return (h,p,valid,local) if return_local else (h,p,valid)
class Pointer(nn.Module):
 def __init__(self,n,d=48):
  super().__init__();self.n=n;self.q=nn.Linear(d,n*d);self.k=nn.Linear(d,d)
 def __call__(self,h,p,valid):
  z=self.q(p).reshape(h.shape[0],self.n,-1)@self.k(h).transpose(0,2,1)/math.sqrt(h.shape[-1]);return mx.where(valid[:,None,:],z,-1e9)
class Model(nn.Module):
 def __init__(self,d=48):
  super().__init__();self.core=Core(d);self.action=nn.Linear(d,4);self.operation=nn.Linear(d,4);self.math_pointer=Pointer(2,d);self.file_pointer=Pointer(1,d)
 def __call__(self,x):
  h,p,valid=self.core(x);s=self.math_pointer(h,p,valid);f=self.file_pointer(h,p,valid)
  return [self.action(p),self.operation(p),s[:,0,:],s[:,1,:],f[:,0,:]]
 def protect(self):
  self.core.freeze();self.operation.freeze();self.math_pointer.freeze()
def snapshot(model):
 mx.eval(model.parameters());return [(k,np.array(v,copy=True)) for k,v in sorted(tree_flatten(model.parameters()))]
def signature(model):
 weights=snapshot(model);h=hashlib.sha256()
 for k,v in weights:h.update(k.encode());h.update(v.tobytes())
 return sum(v.size for k,v in weights),h.hexdigest()

class CallHead(nn.Module):
 def __init__(self,d=48):
  super().__init__();self.action=nn.Linear(d,4);self.operation=nn.Linear(d,4);self.math_pointer=Pointer(2,d);self.file_pointer=Pointer(1,d)
 def __call__(self,h,p,valid):
  s=self.math_pointer(h,p,valid);f=self.file_pointer(h,p,valid);return [self.action(p),self.operation(p),s[:,0,:],s[:,1,:],f[:,0,:]]
class TwoCalls(nn.Module):
 def __init__(self):
  super().__init__();self.core=Core();self.heads=[CallHead(),CallHead()]
 def __call__(self,x):
  h,p,valid=self.core(x);return self.heads[0](h,p,valid)+self.heads[1](h,p,valid)
