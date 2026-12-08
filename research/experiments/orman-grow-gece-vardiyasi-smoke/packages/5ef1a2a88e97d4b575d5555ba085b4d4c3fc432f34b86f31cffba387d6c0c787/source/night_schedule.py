"""Deterministic lesson schedules. Does not read an evaluation bank."""
import numpy as np
from collections import defaultdict
CONDITIONS=[('48 — Eski dersler',48,'old'),('48 — Karma aileler',48,'family'),('48 — Aile + Transfer',48,'transfer'),('96 — Karma aileler',96,'family'),('160 — Karma aileler',160,'family'),('320 — Karma aileler',320,'family'),('96 — Kademeli / tekrarsız',96,'staged_no_replay'),('96 — Kademeli / çapa',96,'staged_replay'),('96 — Hedefli öğretmen',96,'adaptive')]
def staged(base,fam,steps,seed,replay,old,mixed):
 rng=np.random.default_rng(seed+901);cut=steps//3;out=old.copy()
 for i in range(cut,steps):
  out[i]=mixed[i] if replay else rng.integers(len(base),len(base)+len(fam),size=8)
 return out
class PracticeTeacher:
 def __init__(self,base,fam,seed):
  self.rng=np.random.default_rng(seed+123);self.groups=defaultdict(list);self.weights={};self.kinds={};self.offset=len(base)
  for i,r in enumerate(fam):
   self.groups[r['family']].append(i+self.offset);self.kinds[r['family']]='calc' if 'calc' in r['calls'] else 'chat'
  self.weights={k:1. for k in self.groups};self.reverse={j:k for k,ids in self.groups.items() for j in ids}
 def probes(self):
  return [int(j) for ids in self.groups.values() for j in self.rng.choice(ids,size=min(2,len(ids)),replace=False)]
 def update(self,indices,ok):
  by=defaultdict(list)
  for i,v in zip(indices,ok):by[self.reverse[i]].append(bool(v))
  for k,v in by.items():self.weights[k]=1+2*(1-sum(v)/len(v))
  return {k:{'exact':sum(v),'total':len(v),'weight':self.weights[k]} for k,v in by.items()}
 def lesson(self,common):
  out=np.array(common,copy=True)
  for offset,kind in [(4,'chat'),(6,'calc')]:
   keys=[k for k in self.groups if self.kinds[k]==kind];p=np.array([self.weights[k] for k in keys]);p/=p.sum()
   for j in range(offset,offset+2):out[j]=self.rng.choice(self.groups[self.rng.choice(keys,p=p)])
  return out
