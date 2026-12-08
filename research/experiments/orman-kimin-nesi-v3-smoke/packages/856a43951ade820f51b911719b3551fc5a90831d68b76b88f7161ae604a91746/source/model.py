import mlx.core as mx
import mlx.nn as nn
import math,hashlib
import numpy as np
from mlx.utils import tree_flatten
class Block(nn.Module):
 def __init__(self,d=48,h=4):
  super().__init__();self.h=h;self.n1=nn.LayerNorm(d);self.n2=nn.LayerNorm(d);self.qkv=nn.Linear(d,3*d);self.o=nn.Linear(d,d);self.a=nn.Linear(d,2*d);self.b=nn.Linear(2*d,d)
 def __call__(self,x,mask):
  b,t,d=x.shape; h=self.h;k=d//h
  q,key,v=mx.split(self.qkv(self.n1(x)),3,axis=-1)
  def heads(z):return z.reshape(b,t,h,k).transpose(0,2,1,3)
  q,key,v=map(heads,(q,key,v));z=mx.softmax(q@key.transpose(0,1,3,2)/math.sqrt(k)+mask,axis=-1)@v
  x=x+self.o(z.transpose(0,2,1,3).reshape(b,t,d));return x+self.b(nn.gelu(self.a(self.n2(x))))
class Model(nn.Module):
 def __init__(self,vocab,context,d=48):
  super().__init__();self.emb=nn.Embedding(vocab,d);self.charpos=nn.Embedding(context,d);self.wordpos=nn.Embedding(context,d);self.blocks=[Block(d),Block(d)];self.norm=nn.LayerNorm(d);self.fixed1=nn.Linear(3*d,32);self.fixed2=nn.Linear(32,3);self.null=mx.zeros((1,d));self.shared1=nn.Linear(2*d,48);self.shared2=nn.Linear(48,1)
 def __call__(self,x,word,pos,target,candidates,mode):
  valid=x!=0;local=(word[:,:,None]==word[:,None,:])&valid[:,None,:];global_=valid[:,None,:];h=self.emb(x)+self.charpos(pos)
  for i,block in enumerate(self.blocks):
   islocal=mode!='global' and i==0
   if not islocal:h=h+self.wordpos(word)
   h=block(h,mx.where(local if islocal else global_,0.,-1e9)[:,None,:,:])
  h=self.norm(h)
  def pool(mask):
   w=mask.astype(h.dtype);return mx.sum(h*w[:,:,None],axis=1)/mx.maximum(mx.sum(w,axis=1,keepdims=True),1)
  q=pool(target);a=pool(candidates[:,0,:]);b=pool(candidates[:,1,:])
  # Both heads are instantiated in every arm; only the chosen head is active.
  if mode=='pointer':
   def match(v):return self.shared2(nn.gelu(self.shared1(mx.concatenate([q,v],axis=-1))))
   return mx.concatenate([match(a),match(b),match(mx.broadcast_to(self.null,q.shape))],axis=-1)
  return self.fixed2(nn.gelu(self.fixed1(mx.concatenate([q,a,b],axis=-1))))
def signature(model):
 mx.eval(model.parameters());h=hashlib.sha256();n=0
 for k,v in sorted(tree_flatten(model.parameters())):
  a=np.asarray(v);n+=a.size;h.update(k.encode());h.update(a.tobytes())
 return n,h.hexdigest()
