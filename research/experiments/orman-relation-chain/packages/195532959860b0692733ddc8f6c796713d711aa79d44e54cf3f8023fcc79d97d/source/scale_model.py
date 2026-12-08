"""Same existing selector + optional learned scalar question-conditioned threshold.
No target counts or lexical rules enter inference. Zero-init threshold is a reparameterization, not guaranteed improvement.
"""
import mlx.core as mx
import mlx.nn as nn
from alternatives_model import AlternativesProbe
from word_model import WordAtom

class ScaleProbe(AlternativesProbe):
    def __init__(self,dynamic):
        super().__init__(WordAtom(False,False),'A');self.dynamic=dynamic;self.weak_human=False
        self.source_offsets=(0,1,2,3,4);self.loss_kind='hard';self.use_margin=False;self.use_loop=False
        self.threshold=nn.Linear(48,1);self.threshold.weight=mx.zeros_like(self.threshold.weight);self.threshold.bias=mx.zeros_like(self.threshold.bias)
    def focused(self,x,ij,valid,qmask):
        f,z=super().focused(x,ij,valid,qmask)
        if self.dynamic:
            h,_,_=self.atom.core(x);p=mx.sum(h*qmask[:,:,None],axis=1)/mx.maximum(mx.sum(qmask,axis=1,keepdims=True),1)
            f=f-self.threshold(p)
        return f,z
