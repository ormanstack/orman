import math
import mlx.core as mx
import mlx.nn as nn
from model import Core
from speech_bank import V,MAX_OUT

class Attention(nn.Module):
 def __init__(self,d=48):
  super().__init__();self.q=nn.Linear(d,d);self.k=nn.Linear(d,d);self.v=nn.Linear(d,d);self.out=nn.Linear(d,d)
 def __call__(self,x,source,mask):
  b,t,d=x.shape;s=source.shape[1];k=d//4
  def heads(v,n):return v.reshape(b,n,4,k).transpose(0,2,1,3)
  q=heads(self.q(x),t);key=heads(self.k(source),s);value=heads(self.v(source),s)
  a=mx.softmax(q@key.transpose(0,1,3,2)/math.sqrt(k)+mask,axis=-1)@value
  return self.out(a.transpose(0,2,1,3).reshape(b,t,d))

class DecoderBlock(nn.Module):
 def __init__(self,d=48):
  super().__init__();self.n1=nn.LayerNorm(d);self.n2=nn.LayerNorm(d);self.n3=nn.LayerNorm(d);self.self_attention=Attention(d);self.cross_attention=Attention(d);self.a=nn.Linear(d,2*d);self.b=nn.Linear(2*d,d)
 def __call__(self,x,h,valid):
  t=x.shape[1];p=mx.arange(t);causal=mx.where(p[:,None]>=p[None,:],0.,-1e9)[None,None,:,:]
  z=self.n1(x);x=x+self.self_attention(z,z,causal)
  x=x+self.cross_attention(self.n2(x),h,mx.where(valid[:,None,None,:],0.,-1e9))
  return x+self.b(nn.gelu(self.a(self.n3(x))))

class Speech(nn.Module):
 def __init__(self,d=48):
  super().__init__();self.core=Core(d);self.token=nn.Embedding(V,d);self.pos=nn.Embedding(MAX_OUT,d);self.copy_in=nn.Linear(d,d);self.blocks=[DecoderBlock(d),DecoderBlock(d)];self.norm=nn.LayerNorm(d);self.output=nn.Linear(d,V);self.copy_q=nn.Linear(d,d);self.copy_k=nn.Linear(d,d)
 def encode(self,x):
  h,_,valid=self.core(x);return h,valid
 def decode(self,h,valid,previous):
  b,t=previous.shape;d=h.shape[-1];idx=mx.clip(previous-V,0,h.shape[1]-1)
  copied=mx.take_along_axis(h,mx.broadcast_to(idx[:,:,None],(b,t,d)),axis=1)
  z=mx.where((previous>=V)[:,:,None],self.copy_in(copied),self.token(mx.minimum(previous,V-1)))+self.pos(mx.arange(t))[None,:,:]
  for block in self.blocks:z=block(z,h,valid)
  z=self.norm(z);copy=self.copy_q(z)@self.copy_k(h).transpose(0,2,1)/math.sqrt(d)
  return mx.concatenate([self.output(z),mx.where(valid[:,None,:],copy,-1e9)],axis=-1)
 def __call__(self,x,previous):
  h,valid=self.encode(x);return self.decode(h,valid,previous)
