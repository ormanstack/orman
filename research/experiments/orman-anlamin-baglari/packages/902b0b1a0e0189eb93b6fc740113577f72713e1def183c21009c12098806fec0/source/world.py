"""Opaque expression IDs; a synthetic contextual task world. Truth is evaluator/teacher only."""
import numpy as np
from itertools import combinations
V,C,K=36,3,8
N=V*C
SCENARIOS=['stable','contextual','sparse','noisy','shift','combined']

def make(seed,s):
 r=np.random.default_rng(seed)
 # Random relabeling; no task information in expression IDs. Shared defaults and context-specific changes.
 primary=r.integers(K,size=V); truth=np.repeat(primary[:,None],C,axis=1)
 switch={'stable':.08,'contextual':.50,'sparse':.28,'noisy':.28,'shift':.22,'combined':.55}[s]
 for v in range(V):
  for c in range(C):
   rate=.75 if s=='shift' and v>=12 and c==2 else switch
   if r.random()<rate:truth[v,c]=r.choice([k for k in range(K) if k!=primary[v]])
 truth=truth.ravel();targets=np.array([v*C+int(r.integers(C)) for v in range(12,V)],int)
 is_target=np.zeros(N,bool);is_target[targets]=True
 noise=.18 if s in ('noisy','combined') else 0.
 def observation(i):
  t=int(truth[i]); other=r.choice([k for k in range(K) if k!=t],3,replace=False).tolist()
  if r.random()<noise: return sorted(other)
  return sorted([t]+other[:2])
 base=[]
 for i in range(N):
  count=4 if i//C<12 else (0 if s in ('sparse','combined') else 1) if is_target[i] else 2
  base.extend((i,observation(i)) for _ in range(count))
 # Split pair universe before inspecting any ground truth. No pair used for both query and test.
 pairs=np.array([(a*C+c,b*C+c) for c in range(C) for a,b in combinations(range(V),2)],int)
 perm=r.permutation(len(pairs)); trainpool=pairs[perm[:300]]; querypool=pairs[perm[300:600]]; testpairs=pairs[perm[600:]]
 # Hold out pair evaluations involving target expressions, stratify only in evaluator.
 mask=is_target[testpairs].any(1); testpairs=testpairs[mask]; labels=truth[testpairs[:,0]]==truth[testpairs[:,1]]
 pos=testpairs[labels];neg=testpairs[~labels]; size=min(70,len(pos),len(neg));assert size>0
 testpairs=np.concatenate([pos[:size],neg[:size]]);r.shuffle(testpairs)
 # Structured training pairs chosen solely by observed candidate overlap, plus a random half.
 counts=np.ones((N,K));
 for i,cs in base: counts[i,cs]+=1
 p=counts/counts.sum(1,keepdims=True);score=(p[trainpool[:,0]]*p[trainpool[:,1]]).sum(1)
 rank=np.argsort(-score,kind='stable'); chosen=list(rank[:24]); remaining=[j for j in range(len(trainpool)) if j not in chosen];chosen+=r.choice(remaining,24,replace=False).tolist()
 pairs=trainpool[chosen];
 def label(a,b):return int((truth[a]==truth[b]) ^ (r.random()<noise))
 hints=[(int(a),int(b),label(a,b)) for a,b in pairs]; question_answers=[label(a,b) for a,b in querypool]
 extra_one=[(int((a,b)[j%2]),observation(int((a,b)[j%2]))) for j,(a,b) in enumerate(pairs)]
 extra_both=[(int(i),observation(int(i))) for a,b in pairs for i in (a,b)]
 return dict(truth=truth,base=base,targets=targets,groups={'all':targets.tolist(),'shifted':[int(i) for i in targets if truth[i]!=primary[i//C]],'default':[int(i) for i in targets if truth[i]==primary[i//C]]},hints=hints,querypool=querypool,question_answers=question_answers,testpairs=testpairs,extra_one=extra_one,extra_both=extra_both)
