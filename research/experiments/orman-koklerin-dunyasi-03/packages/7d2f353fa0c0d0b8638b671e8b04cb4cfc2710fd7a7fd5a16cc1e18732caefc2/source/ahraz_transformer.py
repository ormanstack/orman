"""Portable causal decoder; MLX training on Metal, NumPy reference inference."""
import base64,io
import numpy as np

def shapes(c):
    v,d,t=c['vocab'],c['dim'],c['context'];f=c.get('ff',4*d);s={'E':(v,d),'P':(t,d),'O':(d,v),'ob':(v,),'fg':(d,),'fb':(d,)}
    for i in range(c['layers']):
        for k,shape in {'qkv':(d,3*d),'att':(d,d),'up':(d,f),'down':(f,d),'g1':(d,),'b1':(d,),'g2':(d,),'b2':(d,)}.items():s[f'{i}_{k}']=shape
    return s

def validate(c):
    if set(c)-{'ff'}!={'vocab','context','dim','heads','layers','seed'} or any(type(x) is not int for x in c.values()):raise ValueError('Invalid transformer config')
    if not (4<=c['vocab']<=256 and 8<=c['context']<=192 and 8<=c['dim']<=64 and 1<=c['heads']<=8 and c['dim']%c['heads']==0 and 1<=c['layers']<=2 and 0<=c['seed']<2**32):raise ValueError('Invalid transformer dimensions')

def initialize(c):
    validate(c);rng=np.random.default_rng(c['seed']);p={}
    for k,s in shapes(c).items():
        if k=='fg' or k.endswith(('_g1','_g2')):p[k]=np.ones(s,np.float32)
        elif len(s)==1:p[k]=np.zeros(s,np.float32)
        else:p[k]=(rng.standard_normal(s)*.02).astype(np.float32)
    return p

def forward(p,x,c,xp=np,tag_ids=None):
    B,T=x.shape;D,H=c['dim'],c['heads'];K=D//H
    def norm(z,g,b):
        a=z-z.mean(axis=-1,keepdims=True);return a/xp.sqrt((a*a).mean(axis=-1,keepdims=True)+1e-5)*g+b
    z=p['E'][x]+p['P'][:T]
    if tag_ids is not None:
        # The tag is already present in the input prefix; add its embedding only
        # at SEP and subsequent positions (no new parameters or future targets).
        present=xp.cumsum((x==2).astype(xp.int32),axis=1)>0
        z=z+present[...,None]*p['E'][tag_ids][:,None,:]
    ix=xp.arange(T);mask=ix[:,None]>=ix[None,:]
    for i in range(c['layers']):
        get=lambda k:p[f'{i}_{k}']
        a=norm(z,get('g1'),get('b1'))@get('qkv');q,k,v=xp.split(a,3,axis=-1)
        q,k,v=[u.reshape(B,T,H,K).transpose(0,2,1,3) for u in (q,k,v)]
        score=xp.where(mask,(q@k.transpose(0,1,3,2))*K**-.5,-1e9)
        score=score-score.max(axis=-1,keepdims=True);w=xp.exp(score);w=w/w.sum(axis=-1,keepdims=True)
        z=z+((w@v).transpose(0,2,1,3).reshape(B,T,D)@get('att'))
        a=norm(z,get('g2'),get('b2'))@get('up');a=.5*a*(1+xp.tanh(.7978845608*(a+.044715*a*a*a)))
        z=z+a@get('down')
    return norm(z,p['fg'],p['fb'])@p['O']+p['ob']

class TransformerLM:
    def __init__(self,config,p,backend='numpy'):
        validate(config);self.config=config;self.p=p;self.xp=np;self.device='numpy'
        if backend=='mlx':
            import mlx.core as mx
            self.xp=mx;self.p={k:mx.array(v) for k,v in p.items()};self.device='mlx'
    def generate(self,prefix,tok,max_new=120):
        ids=list(prefix);out=[];ended=False
        for _ in range(max_new):
            x=self.xp.array([ids[-self.config['context']:]],dtype=self.xp.int32);logits=np.array(forward(self.p,x,self.config,self.xp)[0,-1]);logits[:3]=-np.inf;k=int(logits.argmax());ids.append(k)
            if k==tok.end:ended=True;break
            out.append(k)
        return {'text':tok.decode(out),'ended':ended,'tokens':len(out)}
    def checkpoint(self):
        b=io.BytesIO();np.savez_compressed(b,**{k:np.array(v) for k,v in self.p.items()});return base64.b64encode(b.getvalue()).decode('ascii')
    @classmethod
    def restore(cls,c,data,backend='numpy'):
        validate(c);s=shapes(c)
        with np.load(io.BytesIO(base64.b64decode(data,validate=True)),allow_pickle=False) as z:
            if set(z.files)!=set(s):raise ValueError('Invalid checkpoint keys')
            p={k:z[k] for k in s}
            if any(v.shape!=s[k] or v.dtype!=np.float32 or not np.isfinite(v).all() for k,v in p.items()):raise ValueError('Invalid checkpoint array')
        return cls(c,p,backend)
