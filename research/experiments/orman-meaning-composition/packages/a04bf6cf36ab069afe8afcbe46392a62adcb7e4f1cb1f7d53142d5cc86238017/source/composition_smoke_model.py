"""All arms have the same tensors. No oracle condition/anchor masks at inference.
Fixed five step budget; learned activation and attention, not autonomous halting.
"""
import math
import mlx.core as mx
import mlx.nn as nn
from composition_smoke_data import W,C,VOC

class Block(nn.Module):
    def __init__(self,d):
        super().__init__();self.norm=nn.LayerNorm(d);self.qkv=nn.Linear(d,3*d);self.out=nn.Linear(d,d);self.n2=nn.LayerNorm(d);self.a=nn.Linear(d,2*d);self.b=nn.Linear(2*d,d)
    def __call__(self,x,mask):
        b,t,d=x.shape;v=mx.split(self.qkv(self.norm(x)),3,axis=-1)
        q,k,val=[z.reshape(b,t,4,d//4).transpose(0,2,1,3) for z in v]
        att=mx.softmax(mx.where(mask[:,None,None,:],q@k.transpose(0,1,3,2)/math.sqrt(d//4),-1e9),axis=-1)
        x=x+self.out((att@val).transpose(0,2,1,3).reshape(b,t,d));return x+self.b(nn.gelu(self.a(self.n2(x))))

class Compose(nn.Module):
    def __init__(self,mode,d=48):
        super().__init__();self.mode=mode;self.d=d
        self.char=nn.Embedding(max(VOC.values())+1,d);self.cpos=nn.Embedding(C,d);self.pos=nn.Embedding(W,d);self.cb=Block(d);self.blocks=[Block(d),Block(d)];self.norm=nn.LayerNorm(d)
        self.local=nn.Linear(9*d,d);self.source=nn.Linear(2*d,d);self.query=nn.Linear(2*d,d)
        self.sk=nn.Linear(d,d);self.qk=nn.Linear(d,d);self.sb=nn.Linear(d,1);self.qb=nn.Linear(d,1)
        self.name=nn.Linear(d,1);self.gate=nn.Linear(d,1);self.pool=nn.Linear(d,1)
        self.init=nn.Linear(d,d);self.attq=nn.Linear(d,d);self.attk=nn.Linear(d,d);self.update_state=nn.Linear(2*d,d);self.step_gate=nn.Linear(2*d,1)
    def encode(self,x,qmask):
        b,t,c=x.shape;cm=x!=0;valid=mx.any(cm,axis=-1);source=valid&~qmask
        h=self.char(x)+self.cpos(mx.arange(c))[None,None,:,:];h=self.cb(h.reshape(b*t,c,self.d),cm.reshape(b*t,c)).reshape(b,t,c,self.d)
        local=mx.sum(h*cm[:,:,:,None],axis=2)/mx.maximum(mx.sum(cm,axis=2,keepdims=True),1)
        h=local+self.pos(mx.arange(t))[None,:,:]
        for block in self.blocks:h=block(h,valid)
        h=self.norm(h);s0=local*source[:,:,None];parts=[s0]
        for i in range(1,9):parts.append(mx.concatenate([s0[:,i:],mx.zeros_like(s0[:,:i])],axis=1))
        near=nn.gelu(self.local(mx.concatenate(parts,axis=-1)));s=nn.gelu(self.source(mx.concatenate([h,near],axis=-1)));q=nn.gelu(self.query(mx.concatenate([h,local],axis=-1)))
        return s,q,source
    def match(self,s,q):
        return self.sk(s)@self.qk(q).transpose(0,2,1)/math.sqrt(self.d)+self.sb(s)+self.qb(q).transpose(0,2,1)
    def __call__(self,x,qmask):
        s,q,source=self.encode(x,qmask);n=self.name(s).squeeze(-1);gate=self.gate(q).squeeze(-1);word=self.match(s,q)
        lp=-nn.softplus(-n)
        if self.mode in ('pooled','contrast'):
            a=mx.softmax(mx.where(qmask,self.pool(q).squeeze(-1),-1e9),axis=-1);p=(a[:,None,:]@q)
            lp=lp-nn.softplus(-self.match(s,p).squeeze(-1));extra={}
        elif self.mode=='word':
            a=mx.sigmoid(gate)*qmask;lp=lp+mx.sum(-nn.softplus(-word)*a[:,None,:],axis=-1);extra={}
        else:
            state=mx.tanh(self.init(mx.sum(q*qmask[:,:,None],axis=1)/mx.maximum(mx.sum(qmask,axis=1,keepdims=True),1)))
            coverage=mx.zeros_like(gate);ats=[];acts=[];scores=[];history=[]
            for _ in range(5):
                att=mx.softmax(mx.where(qmask,(self.attq(state)[:,None,:]@self.attk(q).transpose(0,2,1)).squeeze(1)/math.sqrt(self.d)-4.*coverage,-1e9),axis=-1)
                p=(att[:,None,:]@q).squeeze(1);joined=mx.concatenate([state,p],axis=-1);act=self.step_gate(joined).squeeze(-1);a=mx.sigmoid(act);score=self.match(s,p[:,None,:]).squeeze(-1)
                lp=lp-a[:,None]*nn.softplus(-score);coverage=coverage+a[:,None]*att;state=mx.tanh(self.update_state(joined));ats.append(att);acts.append(act);scores.append(score);history.append(lp)
            extra=dict(att=mx.stack(ats,axis=1),act=mx.stack(acts,axis=1),score=mx.stack(scores,axis=-1),history=mx.stack(history,axis=1))
        # p>0.5 iff log(p)>log(0.5). Stable finite logit for BCE.
        lp=mx.minimum(lp,-1e-6);f=lp-mx.log(mx.maximum(1.-mx.exp(lp),1e-6));return mx.where(source,f,-1e9),n,gate,word,extra

def bce(logits,y):return nn.softplus(logits)-logits*y

def balanced(logits,y,mask,axis):
    pos=mask*y;neg=mask*(1.-y)
    return mx.sum(nn.softplus(-logits)*pos,axis=axis)/mx.maximum(mx.sum(pos,axis=axis),1)+mx.sum(nn.softplus(logits)*neg,axis=axis)/mx.maximum(mx.sum(neg,axis=axis),1)

def objective(m,x,q,gold,anchor,cue,atom,stepcue,stepatom,active):
    f,n,g,w,e=m(x,q);source=mx.any(x!=0,axis=-1)&~q
    loss=mx.mean(balanced(f,gold,source,1))+.5*mx.mean(balanced(n,anchor,source,1))
    # Same token-level teaching signal in every arm; only step arm adds intermediate supervision.
    loss=loss+.25*mx.mean(balanced(g,cue,q,1))+.5*mx.mean(balanced(w,atom,anchor[:,:,None]*cue[:,None,:],(1,2)))
    if m.mode in ('step','bridge'):
        al=mx.mean(bce(e['act'],active));att=-mx.sum(stepcue*mx.log(mx.maximum(e['att'],1e-8)))/mx.maximum(mx.sum(active),1)
        sl=mx.mean(balanced(e['score'],stepatom,anchor[:,:,None]*active[:,None,:],(1,2)))
        loss=loss+.4*al+.25*att+.5*sl
    return loss
