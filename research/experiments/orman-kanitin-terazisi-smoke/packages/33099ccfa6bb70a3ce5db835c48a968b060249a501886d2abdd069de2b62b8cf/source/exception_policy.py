"""Outcome-blind, train-only acquisition priorities. No exam or environment truth."""
import numpy as np
import collections
import class_variant as cv
DIST=(cv.FEATURE[:,None,:]!=cv.FEATURE[None,:,:]).sum(axis=2)

def open_evidence(s,rows):
    p,_=cv.predict_brain(s)
    votes=cv.consensus(rows)
    positive=[i for i,y in votes.items() if y==p[i]]
    negative=[i for i,y in votes.items() if y!=p[i]]
    return p,votes,positive,negative

def priority(s,recent,persistent,options,a,night):
    """Return one query; only availability keys, learned predictions and past reports.
    Lexicographic levels: unresolved mismatch, boundary, unseen, refresh.
    Cross-form mismatch and unverified/frozen root retain original acquisition.
    """
    if not options or s['root'] is None or s.get('freeze_since') is not None:return None
    p,votes,pos,neg=open_evidence(s,recent)
    if len({int(cv.F[i]) for i in neg})>=2:return None
    rr=cv.unique_latest(recent);by=collections.defaultdict(dict)
    for i,y,z,e in rr:by[i][z]=(y,e)
    ever=collections.defaultdict(set)
    for i,y,z,e in persistent:ever[i].add(z)
    # Candidate masks containing a confirmed mismatch; exclude confirmed base matches,
    # require same residual on confirmed covered mismatches. Mask space is declared model space.
    masks={}
    for c in neg:
        f=int(cv.F[c]);delta=int(votes[c]^p[c]);valid=[]
        for mi in np.flatnonzero(cv.MATCH[:,c]):
            if any(cv.F[j]==f and cv.MATCH[mi,j] for j in pos):continue
            if any(cv.F[j]==f and cv.MATCH[mi,j] and (votes[j]^p[j])!=delta for j in neg):continue
            valid.append(int(mi))
        masks[c]=valid
    def rank(q):
        i,z=q;known=by[i];fresh=z not in known;now=known.get(z,(None,-1))[1]//1000==night
        # Avoid allocating to stale source refresh if a genuinely independent source is available.
        suspected=i not in votes and any(y!=p[i] for y,e in known.values())
        if suspected and fresh: tier=4;gain=1.
        elif suspected and not now and len(known)>=2: tier=3;gain=.5
        else:
            boundary=0.
            if i not in votes and fresh:
                for c,ms in masks.items():
                    if cv.F[i]!=cv.F[c] or DIST[i,c]!=1:continue
                    frac=float(cv.MATCH[ms,i].mean()) if ms else 0.
                    boundary=max(boundary,.1+4*frac*(1-frac))
            if boundary: tier=3;gain=boundary
            elif not ever[i] and not known:
                same=[j for j in pos if cv.F[j]==cv.F[i]]
                tier=2;gain=float(min((DIST[i,j] for j in same),default=4))
            elif i not in votes and fresh: tier=1;gain=.5
            else: tier=0;gain=float(a['acq'][q])
        return (tier,gain,1-float(a['eta'][z]),-i,-z)
    return max(options,key=rank)
