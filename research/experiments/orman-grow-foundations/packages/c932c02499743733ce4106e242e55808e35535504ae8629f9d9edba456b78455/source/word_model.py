"""Same parameter shapes across four arms. Right indexing uses only raw word length.
Auxiliary reconstruction is an intervention in training only, not inference or source copying.
"""
import mlx.core as mx
import mlx.nn as nn
from model import Core
from bank import C,VOC
from atom_model import Atom,objective as base_atom_loss
from contrasts_model import ContrastsProbe,objective as base_scope_loss

class WordCore(Core):
    def __init__(self,right=False,d=48):
        super().__init__(d);self.right=right
        self.reconstruct_pos=nn.Embedding(C,d)
        self.reconstruct_hidden=nn.Linear(d,d)
        self.reconstruct_out=nn.Linear(d,max(VOC.values())+1)
    def word_features(self,x):
        b,w,c=x.shape;chars=x!=0;valid=mx.any(chars,axis=-1);i=mx.arange(c)
        pos=mx.maximum(mx.sum(chars,axis=-1,keepdims=True)-1-i,0).astype(mx.int32) if self.right else i
        h=self.emb(x)+self.cpos(pos)
        h=self.charblock(h.reshape(b*w,c,-1),chars.reshape(b*w,c)).reshape(b,w,c,-1)
        h=mx.sum(h*chars[:,:,:,None],axis=2)/mx.maximum(mx.sum(chars,axis=2,keepdims=True),1)
        return h,valid
    def __call__(self,x,return_local=False):
        h,valid=self.word_features(x);h=h+self.wpos(mx.arange(x.shape[1]))[None,:,:];local=h
        for block in self.blocks:h=block(h,valid)
        h=self.norm(h);p=mx.sum(h*valid[:,:,None],axis=1)/mx.maximum(mx.sum(valid,axis=1,keepdims=True),1)
        return (h,p,valid,local) if return_local else (h,p,valid)
    def reconstruct(self,x):
        h,_=self.word_features(x);p=self.reconstruct_pos(mx.arange(x.shape[-1]))
        return self.reconstruct_out(nn.gelu(self.reconstruct_hidden(h[:,:,None,:]+p[None,None,:,:])))
    def aux_loss(self,x):
        z=self.reconstruct(x);mask=x!=0
        ce=mx.logsumexp(z,axis=-1)-mx.take_along_axis(z,x[:,:,:,None],axis=-1).squeeze(-1)
        return mx.sum(ce*mask)/mx.maximum(mx.sum(mask),1)

class WordAtom(Atom):
    def __init__(self,right=False,aux=False):
        super().__init__('C');self.core=WordCore(right);self.aux=aux

def atom_loss(atom,x,q,mask,y,anchor,aux_x):
    loss=base_atom_loss(atom,x,q,mask,y,anchor)
    return loss+.2*atom.core.aux_loss(aux_x) if atom.aux else loss

def scope_loss(model,x,ij,v,q,y,slots,focus,read,annotated,aux_x):
    loss=base_scope_loss(model,x,ij,v,q,y,slots,focus,read,annotated)
    return loss+.2*model.atom.core.aux_loss(aux_x) if model.atom.aux else loss
