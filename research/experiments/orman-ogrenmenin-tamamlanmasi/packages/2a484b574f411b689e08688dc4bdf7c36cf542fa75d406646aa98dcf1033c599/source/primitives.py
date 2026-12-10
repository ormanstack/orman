"""Synthetic string-to-transition compositional transfer. No real language or external actions."""
import argparse, hashlib, itertools, json, math, statistics, time, traceback
from pathlib import Path
import numpy as np
ID='orman-anlamin-donusumleri'; N=2048
REG=('related','shifted','noise','outside','ambiguous'); ARMS=('cold','library','gated_library','shuffled','cold_all')
# Base truth table: bit 0 = output at 0, bit 1 = output at 1.
C=np.array(list(itertools.product(range(4),range(4),range(3))),dtype=int)
UNIFORM=np.ones((4,3))/12
NOUNS=('pel','suv','kit'); VERBS=('dar','vek','lom','fus','pir','teg','zor','nuk','bam','cev','gip','rof','sil')
SUFFIXES=('zi','ru','fe','ka','vu','ne','po','mi','du','la','se','go')
def emit(tag,v):print(tag+' '+json.dumps(v,ensure_ascii=False),flush=True)
def hashobj(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def change(op,t):return np.where(t==0,op,np.where(t==1,3-op,np.where(t==2,2,1)))
def predict(n,s,nmod,vmod):
    op=np.where(vmod,change(C[:,0],C[:,1]),C[:,0]); scope=np.where(nmod,C[:,2],0)
    out=np.full(len(C),s,dtype=int)
    for j in range(3):
        active=(scope==1)|((scope==0)&(j==n))|((scope==2)&(j!=n))
        bit=(op>>((s>>j)&1))&1
        out=np.where(active,(out&~(1<<j))|(bit<<j),out)
    return out
CELLS=list(itertools.product(range(3),range(8),range(2),range(2)))
CACHE={x:predict(*x) for x in CELLS}
def parse(row,anchor):
    # Raw string decomposition with observable object names and a base utterance anchor.
    n,v=row['text'].split(); roots=[(i,x) for i,x in enumerate(NOUNS) if n.startswith(x)]
    if len(roots)!=1 or not v.startswith(anchor):raise ValueError('unresolved string')
    i,x=roots[0];return (i,row['before'],n[len(x):],v[len(anchor):])
def design(rows,anchor,ns,vs):
    out=[]
    for row in rows:
        i,s,a,b=parse(row,anchor)
        if a not in ('',ns) or b not in ('',vs):raise ValueError('unknown edit')
        out.append(CACHE[i,s,int(bool(a)),int(bool(b))])
    return np.array(out,dtype=int).T

def record(cell,anchor,ns,vs,base,t,u,r,noise=0,outside=False):
    n,s,nm,vm=cell; y=int(CACHE[cell][base*12+t*3+u])
    if outside and nm and vm:y=s^((7 if s.bit_count()%2 else 1<<n))
    clean=y
    if r.random()<noise:y=int(r.integers(8))
    return {'text':NOUNS[n]+(ns if nm else '')+' '+anchor+(vs if vm else ''),'before':s,'after':y},clean

def ll(rows,anchor,ns,vs,eps=.12):
    if not rows:return np.zeros(len(C))
    p=design(rows,anchor,ns,vs); y=np.array([x['after'] for x in rows]); return np.log(np.where(p==y,1-eps+eps/8,eps/8)).sum(axis=1)
def normalize(x):
    a=np.exp(x-np.max(x));return a/a.sum()
def posterior(rows,anchor,ns,vs,prior):return normalize(ll(rows,anchor,ns,vs)+np.log(np.tile(prior.reshape(-1),4)/4))
def logscore(post,rows,anchor,ns,vs):
    if not rows:return 0.
    p=design(rows,anchor,ns,vs); y=np.array([x['after'] for x in rows]);return float(np.log(.12/8+.88*((p==y)*post[:,None]).sum(axis=0)).sum())
def source(r,ns,vs,t,u):
    trace=[]
    # Raw paired strings with a known plain anchor, not gold semantic labels.
    for i in range(8):
        a=VERBS[i]; base=int(r.integers(4)); cells=[]
        for nm,vm in ((0,0),(1,0),(0,1),(1,1)):
            subset=[x for x in CELLS if x[2:]==(nm,vm)];cells.extend([subset[j] for j in r.choice(len(subset),4,replace=False)])
        rows=[record(x,a,ns,vs,base,t,u,r,.04)[0] for x in cells]
        trace.append({'anchor':a,'records':rows,'role':'fit' if i<6 else 'source_validation'})
    return fit_source(trace)
def fit_source(trace):
    logs=np.zeros((4,3)); validation=[]
    edits=[parse(x,d['anchor'])[2:] for d in trace if d['role']=='fit' for x in d['records']]
    ns,=sorted({a for a,b in edits if a});vs,=sorted({b for a,b in edits if b})
    for d in trace:
        a=d['anchor'];rows=d['records']
        if d['role']=='fit':
            l=ll(rows,a,ns,vs).reshape(4,4,3); mx=l.max(axis=0); logs+=mx+np.log(np.exp(l-mx).mean(axis=0))
        else:validation.append((a,rows[:8],rows[8:]))
    raw=normalize(logs).reshape(4,3); prior=.8*raw+.2*UNIFORM
    gain=sum(logscore(posterior(f,a,ns,vs,prior),v,a,ns,vs)-logscore(posterior(f,a,ns,vs,UNIFORM),v,a,ns,vs) for a,f,v in validation)
    accepted=gain>0
    if not accepted:prior=UNIFORM.copy()
    lib={'noun_edit':ns,'verb_edit':vs,'transform_scope_probability':prior.tolist(),'source_validation_gain':gain,'accepted':bool(accepted),'source_records':trace}
    return lib,prior

