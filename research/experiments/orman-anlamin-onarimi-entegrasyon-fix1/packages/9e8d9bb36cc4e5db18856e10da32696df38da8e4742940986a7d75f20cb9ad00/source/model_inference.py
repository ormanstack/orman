"""Exact finite latent target/source model; quadrature over form prevalence.
Acquisition: mutual information between next report and (latent cell outcome, source grid).
No truth/regime/exam labels accepted by inference.
"""
from source_model import *
Q,W0=np.polynomial.legendre.leggauss(14); R2=(Q+1)/2; W2=W0/2*6*R2*(1-R2); W2/=W2.sum()
GRIDS={'old':(RG,RW),'two':(np.r_[.025,R2],np.r_[.9,.1*W2])}

def ent(p,axis=-1):return -(p*np.log(np.maximum(p,1e-300))).sum(axis=axis)
def infer(rows,prior,kind='two',teacher=(),matrix=None):
 matrix=CMAT if matrix is None else np.asarray(matrix)
 c=observed_counts(rows);n=c.sum(2); etas=ETAS; ew=EW
 ll=np.einsum('ks,scv->kcv',np.log(1-etas+etas/8),c)+np.einsum('ks,scv->kcv',np.log(etas/8),n[:,:,None]-c)
 # teacher: independent, assumed 5% uniform noise; actual reliability may differ.
 for i,y in teacher:
  ll[:,i,:]+=math.log(.05/8);ll[:,i,y]+=math.log((.95+.05/8)/(.05/8))
 shifts=ll.max(2);L=np.exp(ll-shifts[:,:,None]);base=L[:,np.arange(96)[None,:],matrix];allL=L.sum(2);alt=np.maximum((allL[:,None,:]-base)/7,1e-300)
 rg,rw=GRIDS[kind];g=rg[None,None,:,None]; logm=[];cond=[]
 for ix in IX:
  v=(1-g)*base[:,:,None,ix]+g*alt[:,:,None,ix];l=np.log(v).sum(3)+np.log(rw)[None,None,:];mx=l.max(2);m=mx+np.log(np.exp(l-mx[:,:,None]).sum(2));logm.append(m);cond.append(np.exp(l-m[:,:,None]))
 joint=np.log(ew)[:,None]+shifts.sum(1)[:,None]+np.log((prior.ravel() if prior.size==48 else np.tile(prior.ravel(),4)/4))[None,:]+np.sum(logm,axis=0);post=normalize(joint);p=post.sum(0);kp=post.sum(1);pk=np.zeros((len(etas),96,8));cell=np.zeros(96);dirty=[];rho=[]
 for f,ix in enumerate(IX):
  hp=post[:,:,None]*cond[f];dirty.append(hp[:,:,1:].sum());rho.append((hp*rg[None,None,:]).sum());b=base[:,:,None,ix];a=alt[:,:,None,ix];v=(1-g)*b+g*a;wb=(hp[:,:,:,None]*(1-g)/v).sum(2)*base[:,:,ix];wa=(hp[:,:,:,None]*g/v/7).sum(2)
  for y in range(8):
   eq=matrix[:,ix]==y;pk[:,ix,y]=np.einsum('khc,hc->kc',wb,eq)+np.einsum('khc,kc->kc',wa*(~eq)[None,:,:],L[:,ix,y])
  cell[ix]=np.einsum('khc,khc->c',wa,allL[:,None,ix]-base[:,:,ix])
 prob=pk.sum(0);assert np.allclose(prob.sum(1),1,atol=1e-8)
 # I((Y*,eta);report): entropy of report minus expected entropy of noise channel.
 acq=np.empty((96,NS));noise_ent=[]
 for s in range(NS):
  e=etas[:,s];pv=(pk*(1-e[:,None,None])).sum(0)+(kp*e).sum()/8
  h=ent(np.stack([1-e+e/8]+[e/8]*7,axis=1));acq[:,s]=ent(pv)-kp@h
 return {'root':p,'dirty':np.array(dirty),'rho':np.array(rho),'cell':cell,'prob':prob,'eta':kp@etas,'acq':acq}
