"""Synthetic worlds: anonymous binary observations, no context category labels supplied to learner."""
import numpy as np
from itertools import combinations
C,K,A,V=16,6,12,16
SCENARIOS=['single','conjunction','parity','sparse','noisy','revision','exceptions','outside-family']

def bank(x):
    maps=[]; names=[]
    for mask in range(16):
        cols=[j for j in range(4) if mask>>j&1]
        m=x[:,cols] @ (2**np.arange(len(cols))) if cols else np.zeros(C,int)
        maps.append(m);names.append('mask-'+str(mask))
    for a,b in combinations(range(4),2):
        maps.append(x[:,a]^x[:,b]);names.append('xor-%d-%d'%(a,b))
    return np.array(maps,int),names

def make(seed,s):
    r=np.random.default_rng(seed);x=((np.arange(C)[:,None]>>np.arange(4))&1)[r.permutation(C)]
    maps,names=bank(x)
    if s=='single': true_i=int(r.choice([1,2,4,8]))
    elif s=='parity': true_i=int(r.integers(16,22))
    else:true_i=int(r.choice([3,5,6,9,10,12]))
    truthmap=maps[true_i].copy()
    if s=='outside-family':
        truthmap=r.permutation(np.repeat(np.arange(4),4));true_i=-1
    truth=r.integers(K,size=(A+V,C))
    for v in range(A+V):
        # Distinct tasks within a true group family wherever possible; group-to-task mapping is expression-specific.
        vals=r.choice(K,int(truthmap.max())+1,replace=False)
        truth[v]=vals[truthmap]
        if s=='exceptions' and v>=A:
            c=int(r.integers(C));truth[v,c]=r.choice([k for k in range(K) if k!=truth[v,c]])
    order=r.permutation(C);test=order[:4];query=order[4:8];train=order[8:]
    # No answer for a test context is given. Anchors are disjoint expressions.
    noise=.25 if s=='noisy' else .10
    def candidates(t,wrong=False):
        others=r.choice([k for k in range(K) if k!=t],3,replace=False)
        return sorted(others.tolist() if wrong or r.random()<noise else [int(t),*others[:2].tolist()])
    anchors=[(v,c,candidates(int(truth[v,c]))) for v in range(A) for c in range(C) for _ in range(2)]
    obs=[]
    for v in range(V):
        cs=r.choice(train,2 if s=='sparse' else 5,replace=False)
        for j,c in enumerate(cs):
            obs.append((v,int(c),candidates(int(truth[A+v,c]),s=='revision' and j<3)))
    qanswers=np.empty((V,len(query)),int);qnoise=.20 if s=='noisy' else .05
    for v in range(V):
        for j,c in enumerate(query):
            t=int(truth[A+v,c]);qanswers[v,j]=r.choice([k for k in range(K) if k!=t]) if r.random()<qnoise else t
    # Evaluation pairs fixed independently of labels. Every pair involves a held context.
    pairs=np.array([(a,b,j) for a,b in combinations(range(V),2) for j in range(len(test))]);pairs=pairs[r.permutation(len(pairs))[:96]]
    return dict(x=x,maps=maps,names=names,true_i=true_i,truthmap=truthmap,truth=truth[A:][:,test],anchors=anchors,obs=obs,test=test,query=query,train=train,qanswers=qanswers,pairs=pairs,intervention=r.permutation(C),qnoise=qnoise)
