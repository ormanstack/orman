"""Observed evidence only. A stable probe is not proof of global stability."""
import numpy as np
import class_variant as cv
import equivalence as eq
U=eq.full_prior(np.ones((4,3))/12,'balanced')
def patched(s):return {int(i) for c in s['patches'] for i in cv.region(c)}
def anchors(s,train):
    if s['root'] is None:return {}
    p,_=cv.predict_brain(s);old=s.get('anchor_memory',{}) if s.get('anchor_root')==s['root'] else {}
    d={int(i):int(y) for i,y in old.items() if int(i) in train and p[int(i)]==y and int(i) not in patched(s)}
    # Only independently agreeing ordinary reports, observed before the current night.
    for i,y in cv.consensus([r for r in s['history'] if r[0] in train]).items():
        if y==p[i] and i not in patched(s) and int(cv.F[i]) in s['base_forms']:d[i]=y
    return d

def evidence(s,rows):
    # Patch scopes excluded symmetrically rather than treating an old patch as a root change.
    rr=[r for r in cv.unique_latest(rows) if r[0] not in patched(s)]
    a=eq.infer(rr,U,'two');r=int(s['root']);p=float(a['root'][r]);bf=(1-p)/max(p,1e-300)/(len(eq.GROUPS)-1)
    alt=a['root'].copy();alt[r]=0;alt/=max(float(alt.sum()),1e-300)
    return bf,alt

def probe(s,known,newrows,left,remaining):
    if s['root'] is None or remaining!=2:return None
    expected,_=cv.predict_brain(s);votes=cv.consensus(newrows);bad=[i for i,y in votes.items() if y!=expected[i]]
    if s.get('freeze_since') is None and len({int(cv.F[i]) for i in bad})<2:return None
    _,alt=evidence(s,newrows);rank=[]
    for i,y in known.items():
        if i in bad or i in votes:continue
        zz=[z for j,z in left if j==i]
        if len(zz)<2:continue
        rank.append((float(alt@(cv.CMAT[:,i]!=y)),int(cv.F[i]) not in {int(cv.F[j]) for j in bad},-i,i,sorted(zz)[:2]))
    if not rank:return None
    _,_,_,i,zz=max(rank);return [(i,z) for z in zz]

def assess(s,known,rows,mode):
    expected,_=cv.predict_brain(s);v=cv.consensus(rows)
    bad=[i for i,y in v.items() if y!=expected[i]]
    stable=[i for i,y in v.items() if known.get(i)==y and expected[i]==y]
    changed=[i for i,y in v.items() if i in known and known[i]!=y]
    bf,alt=evidence(s,rows)
    # Require an unchanged anchor that actually discriminates against the alternative distribution.
    discriminating=[i for i in stable if float(alt@(cv.CMAT[:,i]!=expected[i]))>=.25]
    # Conservative: never bypass if no independently corroborated discriminating anchor.
    safe=bool(discriminating) and (mode=='anchor' or bf<1.)
    return dict(bad=bad,stable=stable,changed=changed,discriminating=discriminating,bf=float(bf),safe=safe)
