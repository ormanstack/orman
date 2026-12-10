"""Read-only execution layer, isolated from admission and acquisition."""
import numpy as np
import class_variant as cv
DIST=(cv.FEATURE[:,None,:]!=cv.FEATURE[None,:,:]).sum(axis=2)
NEAR=(DIST<=1)&(cv.F[:,None]==cv.F[None,:])

def predict(s,soft=False,coverage=False):
 p,ok=cv.predict_brain(s);base_ok=ok.copy();patch=np.zeros(96,bool)
 for c in s['patches']:patch[cv.region(c)]=True
 if coverage and s['root'] is not None:
  base=cv.CMAT[s['root']];rr=cv.unique_latest(s.get('coverage_evidence',[]));votes=cv.consensus(rr)
  positive=[i for i,y in votes.items() if y==base[i]]
  # Only unresolved mismatches count as pending suspicion; confirmed conflicts
  # are handled by the existing contested-cell/patch machinery.
  suspect=[i for i,y,z,e in rr if y!=base[i] and i not in votes and not patch[i]]
  good=NEAR[:,positive].any(axis=1);bad=NEAR[:,suspect].any(axis=1)
  ok &= patch | (good & ~bad)
 if soft and s.get('freeze_since') is not None:
  # While frozen, only exact independently confirmed current-epoch outputs survive.
  votes=cv.consensus(s.get('freeze_evidence',[]));ok &= np.array([votes.get(i)==int(p[i]) for i in range(96)])
 return p,ok,base_ok
