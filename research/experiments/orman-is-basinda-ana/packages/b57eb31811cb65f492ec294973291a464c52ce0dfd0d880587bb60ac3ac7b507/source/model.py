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
  b,t,d=x.shape;k=d//4
  q,k1,v=mx.split(self.qkv(self.n1(x)),3,axis=-1)
  def h(z):return z.reshape(b,t,4,k).transpose(0,2,1,3)
  q,k1,v=map(h,(q,k1,v));mask=mx.where(valid[:,None,None,:],0.,-1e9)
  z=mx.softmax(q@k1.transpose(0,1,3,2)/math.sqrt(k)+mask,axis=-1)@v
  x=x+self.out(z.transpose(0,2,1,3).reshape(b,t,d));return x+self.b(nn.gelu(self.a(self.n2(x))))
class Model(nn.Module):
 def __init__(self,d=48):
  super().__init__();self.emb=nn.Embedding(max(VOC.values())+1,d);self.cpos=nn.Embedding(C,d);self.wpos=nn.Embedding(W,d);self.charblock=Block(d);self.blocks=[Block(d),Block(d)];self.norm=nn.LayerNorm(d);self.action=nn.Linear(d,4);self.operation=nn.Linear(d,4);self.fixed=nn.Linear(d,3*W);self.query=nn.Linear(d,3*d);self.key=nn.Linear(d,d)
 def __call__(self,x,mode):
  b,w,c=x.shape;chars=x!=0;valid=mx.any(chars,axis=-1);h=self.emb(x)+self.cpos(mx.arange(c))[None,None,:,:]
  h=self.charblock(h.reshape(b*w,c,-1),chars.reshape(b*w,c)).reshape(b,w,c,-1)
  h=mx.sum(h*chars[:,:,:,None],axis=2)/mx.maximum(mx.sum(chars,axis=2,keepdims=True),1)
  h=h+self.wpos(mx.arange(w))[None,:,:]
  for block in self.blocks:h=block(h,valid)
  h=self.norm(h);p=mx.sum(h*valid[:,:,None],axis=1)/mx.maximum(mx.sum(valid,axis=1,keepdims=True),1)
  if mode=='pointer':s=self.query(p).reshape(b,3,-1)@self.key(h).transpose(0,2,1)/math.sqrt(h.shape[-1])
  else:s=self.fixed(p).reshape(b,3,w)
  s=mx.where(valid[:,None,:],s,-1e9)
  return [self.action(p),self.operation(p),s[:,0,:],s[:,1,:],s[:,2,:]]
def signature(model):
 mx.eval(model.parameters());h=hashlib.sha256();n=0
 for k,v in sorted(tree_flatten(model.parameters())):
  a=np.asarray(v);n+=a.size;h.update(k.encode());h.update(a.tobytes())
 return n,h.hexdigest()
