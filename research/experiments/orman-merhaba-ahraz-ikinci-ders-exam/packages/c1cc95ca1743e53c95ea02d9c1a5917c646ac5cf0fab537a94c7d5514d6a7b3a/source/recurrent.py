"""Small shared recurrent causal LM; NumPy only, full truncated-window BPTT."""
import numpy as np
from model import TinyLM
class RecurrentLM(TinyLM):
    def __init__(self,vocab,context=192,dim=24,hidden=64,seed=42):
        self.config=dict(vocab=vocab,context=context,dim=dim,hidden=hidden,seed=seed)
        r=np.random.default_rng(seed);self.rng=r
        def mat(a,b):return (r.standard_normal((a,b))/np.sqrt(a)).astype('f')
        self.p={'E':mat(vocab,dim),'W':mat(dim,hidden),'R':mat(hidden,hidden),'b':np.zeros(hidden,'f'),'O':mat(hidden,vocab),'c':np.zeros(vocab,'f')}
        self.m={k:np.zeros_like(v) for k,v in self.p.items()};self.v={k:np.zeros_like(v) for k,v in self.p.items()};self.step=0
    def forward(self,x):
        p=self.p; h=np.zeros((len(x),self.config['hidden']),'f'); states=[h];cand=[];mask=[]
        # skip leading columns that are entirely padding; keep per-row padding masked
        cols=np.flatnonzero(np.any(x!=0,axis=0));x=x[:,cols[0]:] if len(cols) else x[:,-1:]
        for j in range(x.shape[1]):
            a=np.tanh(p['E'][x[:,j]]@p['W']+h@p['R']+p['b']); m=(x[:,j]!=0)[:,None]; h=np.where(m,a,h);states.append(h);cand.append(a);mask.append(m)
        z=h@p['O']+p['c'];z-=z.max(axis=1,keepdims=True);q=np.exp(z);q/=q.sum(axis=1,keepdims=True)
        return (x,states,cand,mask),h,q
    def train(self,x,y,lr=.002):
        p=self.p;(x,states,cand,mask),h,q=self.forward(x);ix=np.arange(len(y));loss=float(-np.log(np.maximum(q[ix,y],1e-30)).mean());q[ix,y]-=1;q/=len(y)
        g={k:np.zeros_like(v) for k,v in p.items()};g['O']=h.T@q;g['c']=q.sum(0);dh=q@p['O'].T
        for j in range(x.shape[1]-1,-1,-1):
            dz=dh*mask[j]*(1-cand[j]**2); e=p['E'][x[:,j]];g['W']+=e.T@dz;g['R']+=states[j].T@dz;g['b']+=dz.sum(0);np.add.at(g['E'],x[:,j],dz@p['W'].T);dh=dh*(~mask[j])+dz@p['R'].T
        scale=min(1.,1./(1e-12+np.sqrt(sum(float(np.sum(v*v)) for v in g.values()))));self.step+=1
        for k in p:
            v=g[k]*scale;self.m[k]=.9*self.m[k]+.1*v;self.v[k]=.999*self.v[k]+.001*v*v;p[k]-=lr*(self.m[k]/(1-.9**self.step))/(np.sqrt(self.v[k]/(1-.999**self.step))+1e-8)
        return loss
