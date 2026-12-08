"""One parameter-shared learned step, independent of requested answer count.
P: step index only; R: previous soft read and focus; C: also soft question coverage.
Same forward for training and inference, no teacher forcing or hard source inhibition.
"""
import math
import mlx.core as mx
import mlx.nn as nn

class LoopProbe(nn.Module):
    def __init__(self,atom,mode,d=48):
        super().__init__();self.atom=atom;self.mode=mode
        self.span=nn.Linear(2*d,d);self.key=nn.Linear(d,d);self.query=nn.Linear(d,d)
        self.step_embed=nn.Linear(3,d);self.position=nn.Linear(3,d,bias=False)
        self.state_update=nn.Linear(3*d,d);self.cover=nn.Linear(1,1,bias=False);self.stop=nn.Linear(d,1)
    def __call__(self,x,ij,valid,qmask,steps=3):
        words=mx.any(x!=0,axis=-1);source=words&~qmask
        h,p,w,_,local=self.atom.features(x,qmask,words,anchor_mask=source,return_local=True)
        b,k,_=ij.shape;d=h.shape[-1];scale=math.sqrt(d)
        def gather(a):return mx.take_along_axis(h,mx.broadcast_to(a[:,:,None],(b,k,d)),axis=1)
        def span_prior(a):return .5*(mx.take_along_axis(a,ij[:,:,0],axis=1)+mx.take_along_axis(a,ij[:,:,1],axis=1))
        key=self.key(nn.gelu(self.span(mx.concatenate([gather(ij[:,:,0]),gather(ij[:,:,1])],axis=-1))))
        prior=span_prior(w);v=self.atom.match(local);v=v/mx.sqrt(mx.sum(v*v,axis=-1,keepdims=True)+1e-6);sim=8*(v@v.transpose(0,2,1))
        rel=(mx.cumsum(qmask.astype(mx.float32),axis=1)-.5)/mx.maximum(mx.sum(qmask,axis=1,keepdims=True),1)
        pos=self.position(mx.stack([rel,rel*rel,mx.ones_like(rel)],axis=-1));state=mx.zeros_like(p);coverage=mx.zeros_like(rel);result=[]
        for t in range(steps):
            s=t/(t+1.);step=self.step_embed(mx.array([[s,s*s,1.]],dtype=mx.float32));query=self.query(p)+step+state
            att=mx.sum((h+pos)*query[:,None,:],axis=-1)/scale
            if self.mode=='C':att=att+self.cover(coverage[:,:,None]).squeeze(-1)
            logatt=mx.where(qmask,att,-1e9);logatt=logatt-mx.logsumexp(logatt,axis=-1,keepdims=True);focus=mx.exp(logatt)
            context=(focus[:,None,:]@h).squeeze(1);read_query=query+context
            anchor=mx.where(source,mx.logsumexp(sim+logatt[:,None,:],axis=-1),0.)
            shifts=[]
            for delta in range(-3,4):
                if delta<0:shifts.append(mx.concatenate([mx.zeros_like(anchor[:,:-delta]),anchor[:,:delta]],axis=1))
                elif delta>0:shifts.append(mx.concatenate([anchor[:,delta:],mx.zeros_like(anchor[:,:delta])],axis=1))
                else:shifts.append(anchor)
            align=mx.sum(mx.stack(shifts,axis=-1)*self.atom.offset_weights(p+context)[:,None,:],axis=-1)
            scores=(read_query[:,None,:]@key.transpose(0,2,1)).squeeze(1)/scale+prior+span_prior(align)
            z=mx.concatenate([self.stop(read_query),scores[:,1:]],axis=-1);z=mx.where(valid,z,-1e9);result.append(z)
            probs=mx.softmax(z,axis=-1);read=(probs[:,None,1:]@key[:,1:,:]).squeeze(1)
            if self.mode!='P':state=mx.tanh(self.state_update(mx.concatenate([state,context,read],axis=-1)))
            if self.mode=='C':coverage=coverage+focus*(1-probs[:,0:1])
        return mx.stack(result,axis=1)

def loss(m,x,ij,v,q,y,slots):
    z=m(x,ij,v,q,steps=y.shape[1]);safe=y|((slots==0)[:,:,None]&(mx.arange(y.shape[-1])[None,None,:]==0))
    ce=mx.logsumexp(z,axis=-1)-mx.logsumexp(mx.where(safe,z,-1e9),axis=-1)
    return mx.mean(mx.sum(ce*slots,axis=1)/mx.maximum(mx.sum(slots,axis=1),1))
