import model as m

def ce(z,y,x):
 lab=y[:,1:];mask=lab!=0;v=-x.take_along_axis(z,lab[:,:,None],axis=-1)[:,:,0];return (v*mask).sum()/x.maximum(mask.sum(),1)
def teacher(p,q,y,x):return m.forward(p,q,y[:,:-1],x,'surface','address',trace=True)
def loss(p,q,q2,y,off,aligned,x,arm,tz=None,ta=None):
 if arm=='canonical_low':return ce(teacher(p,q,y,x)[0],y,x)
 z,_,alpha,g=teacher(p,q2,y,x);l=ce(z,y,x)
 if arm=='replay':return .5*l+.5*ce(teacher(p,q,y,x)[0],y,x)
 if arm not in ('logit_kl','pointer_kl','freeze_pointer_kl','proxy_pointer_kl'):return l
 lab=y[:,1:]; mask=lab!=0; # only correct teacher-forced whole sequences provide soft targets
 ok=((tz.argmax(-1)==lab)|(~mask)).all(-1);mm=mask*ok[:,None]
 kl=(x.exp(tz)*(tz-z)).sum(-1);l=l+.5*(kl*mm).sum()/x.maximum(mm.sum(),1)
 if arm=='logit_kl':return l
 # Map old positions into the new prefix-shifted sentence; no fabricated alignment for paraphrases.
 idx=x.arange(q.shape[1])[None,:]+off[:,None];idx=x.minimum(idx,q2.shape[1]-1)
 ix=x.broadcast_to(idx[:,None,:],ta.shape);picked=x.take_along_axis(alpha,ix,axis=-1)
 # PAD attention is zero; added-prefix attention is penalized via unnormalized gathered mass.
 pk=(ta*(x.log(ta+1e-8)-x.log(picked+1e-8))).sum(-1);am=mm*aligned[:,None]
 return l+.5*(pk*am).sum()/x.maximum(am.sum(),1)
