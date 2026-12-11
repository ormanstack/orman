"""Small causal neural LM, trained from scratch with NumPy and Adam."""
import io,base64
import numpy as np
class TinyLM:
    def __init__(self,vocab,context=192,dim=12,hidden=96,seed=42):
        self.config=dict(vocab=vocab,context=context,dim=dim,hidden=hidden,seed=seed)
        r=np.random.default_rng(seed); self.rng=r
        self.p={'E':(r.standard_normal((vocab,dim))*.12).astype('f'), 'W':(r.standard_normal((context*dim,hidden))/np.sqrt(context*dim)).astype('f'),'b':np.zeros(hidden,'f'),'O':(r.standard_normal((hidden,vocab))/np.sqrt(hidden)).astype('f'),'c':np.zeros(vocab,'f')}
        self.m={k:np.zeros_like(v) for k,v in self.p.items()};self.v={k:np.zeros_like(v) for k,v in self.p.items()};self.step=0
    def forward(self,x):
        p=self.p; f=p['E'][x].reshape(len(x),-1); h=np.tanh(f@p['W']+p['b']); z=h@p['O']+p['c']; z-=z.max(axis=1,keepdims=True); q=np.exp(z); q/=q.sum(axis=1,keepdims=True);return f,h,q
    def loss(self,x,y):
        q=self.forward(x)[2];return float(-np.log(np.maximum(q[np.arange(len(y)),y],1e-30)).mean())
    def train(self,x,y,lr=.002):
        p=self.p;f,h,q=self.forward(x); ix=np.arange(len(y)); loss=float(-np.log(np.maximum(q[ix,y],1e-30)).mean());q[ix,y]-=1;q/=len(y)
        dh=(q@p['O'].T)*(1-h*h); df=(dh@p['W'].T).reshape(len(x),x.shape[1],-1); ge=np.zeros_like(p['E']);np.add.at(ge,x,df)
        g={'E':ge,'W':f.T@dh,'b':dh.sum(0),'O':h.T@q,'c':q.sum(0)};self.step+=1
        for k in p:
            self.m[k]=.9*self.m[k]+.1*g[k];self.v[k]=.999*self.v[k]+.001*g[k]**2
            p[k]-=lr*(self.m[k]/(1-.9**self.step))/(np.sqrt(self.v[k]/(1-.999**self.step))+1e-8)
        return loss
    def window(self,ids,pad=0):
        n=self.config['context'];return [pad]*max(0,n-len(ids))+list(ids[-n:])
    def generate(self,prefix,tok,max_new=120):
        ids=list(prefix); out=[];ended=False
        for _ in range(max_new):
            q=self.forward(np.array([self.window(ids)],dtype=np.int32))[2][0];q[:3]=0; k=int(q.argmax());ids.append(k)
            if k==tok.end: ended=True;break
            out.append(k)
        return {'text':tok.decode(out),'ended':ended,'tokens':len(out)}
    def checkpoint(self):
        b=io.BytesIO();np.savez_compressed(b,**self.p);return base64.b64encode(b.getvalue()).decode('ascii')
    @classmethod
    def restore(cls,config,data):
        m=cls(**config)
        with np.load(io.BytesIO(base64.b64decode(data)),allow_pickle=False) as z:
            for k in m.p:
                if z[k].shape!=m.p[k].shape or not np.isfinite(z[k]).all():raise ValueError('Invalid checkpoint')
                m.p[k][...]=z[k]
        return m
