"""Read-only execution layer, isolated from admission and acquisition."""
import numpy as np
import class_variant as cv
DIST=(cv.FEATURE[:,None,:]!=cv.FEATURE[None,:,:]).sum(axis=2)
NEAR=(DIST<=1)&(cv.F[:,None]==cv.F[None,:])

def predict(s,soft=False,coverage=False):
 p,ok=cv.predict_brain(s);base_ok=ok.copy();patch=np.zeros(96,bool)
 for c in s['patches']:patch[cv.region(c)]=True
 if coverage and s['root'] is not None:
  # Only corroborated contradictions not explained by an admitted patch.
  rr=cv.unique_latest(s.get('coverage_evidence',[]));votes=cv.consensus(rr)
  positive=[i for i,y in votes.items() if y==p[i]]
  negative=[i for i,y in votes.items() if y!=p[i]]
  for f in range(4):
   ix=np.flatnonzero(cv.F==f);pos=[i for i in positive if cv.F[i]==f];neg=[i for i in negative if cv.F[i]==f]
   if not neg:continue
   dn=DIST[np.ix_(ix,neg)].min(axis=1)
   dp=DIST[np.ix_(ix,pos)].min(axis=1) if pos else np.full(len(ix),np.inf)
   ok[ix] &= patch[ix] | (dn>dp)
 if soft and s.get('freeze_since') is not None:
  # While frozen, only exact independently confirmed current-epoch outputs survive.
  votes=cv.consensus(s.get('freeze_evidence',[]));ok &= np.array([votes.get(i)==int(p[i]) for i in range(96)])
 return p,ok,base_ok
