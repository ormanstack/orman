import numpy as np
from ahraz_transformer import forward

def encode_pairs(rows,tok):
    seq=[]; masks=[];lens=[]
    for q,a in rows:
        u=[tok.user]+tok.encode(q)+[tok.end,tok.ahraz];v=tok.encode(a)+[tok.end];seq.append(u+v);lens.append(len(u));masks.append([0]*(len(u)-1)+[1]*len(v))
    n=max(map(len,seq))-1
    x=np.array([z[:-1]+[0]*(n+1-len(z)) for z in seq],np.int32);y=np.array([z[1:]+[0]*(n+1-len(z)) for z in seq],np.int32);am=np.array([m+[0]*(n-len(m)) for m in masks],np.float32)
    um=((x!=0)&(y!=0)).astype(np.float32)-am
    return x,y,am,um,np.array(lens,np.int32)

def logprob(z,y,xp):
    return xp.take_along_axis(z,y[...,None],axis=-1)[...,0]-(xp.log(xp.exp(z-z.max(axis=-1,keepdims=True)).sum(axis=-1))+z.max(axis=-1))

def conditional(p,c,tok,rows,xp=np):
    x,y,a,_,_=encode_pairs(rows,tok);x,y,a=map(xp.array,(x,y,a));lp=logprob(forward(p,x,c,xp),y,xp);mask=a*(y!=tok.end)
    return -float((lp*mask).sum().item())/(sum(len(t[1]) for t in rows)*np.log(2))

def knn_probs(h,keys,targets,vocab,k=16,tau=.1):
    h=np.asarray(h,dtype=np.float64);keys=np.asarray(keys,dtype=np.float64);h=h/(np.linalg.norm(h)+1e-12);keys=keys/(np.linalg.norm(keys,axis=1,keepdims=True)+1e-12)
    sim=keys@h;ix=np.argsort(-sim,kind='stable')[:min(k,len(sim))];w=np.exp((sim[ix]-sim[ix].max())/tau);w/=w.sum();return np.bincount(np.asarray(targets)[ix],weights=w,minlength=vocab)

def make_memory(p,c,tok,rows,xp=np):
    x,y,a,_,_=encode_pairs(rows,tok);_,h=forward(p,xp.array(x),c,xp,hidden=True);mask=a.astype(bool);return np.array(h)[mask],y[mask]

def mix_probs(z,h,keys,targets,lam):
    lm=np.exp(z-z.max());lm/=lm.sum();kn=knn_probs(h,keys,targets,len(lm));return (1-lam)*lm+lam*kn

def guard_schedule(n,age,loss,anchor,strikes,cool,lp):
    stale=[i for i in range(n) if age[i]>=2*n]
    if stale:return max(stale,key=lambda i:age[i]),'coverage'
    alarm=[i for i in range(n) if strikes[i]>=2 and not cool[i] and loss[i]-anchor[i]>.06]
    if alarm:return max(alarm,key=lambda i:loss[i]-anchor[i]),'guard'
    return max(range(n),key=lambda i:lp[i]+.01*age[i]),'progress'
