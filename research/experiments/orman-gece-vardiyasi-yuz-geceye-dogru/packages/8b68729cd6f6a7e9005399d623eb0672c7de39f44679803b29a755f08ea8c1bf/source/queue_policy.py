"""Outcome-blind queue and cross-form watch; only observed reports and available keys."""
import numpy as np
import class_variant as cv

def cross_check(s,newrows,left,a):
    if s['root'] is None or s.get('freeze_since') is not None:return None
    p,_=cv.predict_brain(s);votes=cv.consensus(newrows)
    bad={int(cv.F[i]) for i,y in votes.items() if y!=p[i]}
    if len(bad)!=1:return None
    other=set(s['base_forms'])-bad
    if not other or any(int(cv.F[i]) in other for i in votes):return None
    seen={}
    for i,y,z,e in cv.unique_latest(newrows):seen.setdefault(i,[]).append((z,y))
    candidates=[]
    for i,z in left:
        if int(cv.F[i]) not in other:continue
        v=seen.get(i,[])
        if v and any(y!=v[0][1] for _,y in v):continue
        # At least two current-night sources can be obtained, not a single report freeze.
        if len({zz for zz,_ in v}|{zz for j,zz in left if j==i})<2:continue
        candidates.append((i,z))
    return max(candidates,key=lambda q:(bool(seen.get(q[0])),float(a['acq'][q]),-q[0],-q[1]),default=None)

def region(c):return set(map(int,cv.region(c)))
def broader(a,b):return a['form']==b['form'] and a['root']==b['root'] and a['delta']==b['delta'] and region(b)<region(a)
def accessible(c,val,pair):return sum(i in region(c) and len(pair(i))>=2 for i in val)>=2

def select_candidates(existing,generated,val,pair):
    """When an old candidate can be checked, don't enqueue unrelated new proposals.
    Broadening proposals are allowed in the same family; blocked old candidates remain.
    """
    actionable=[c for c in existing if accessible(c,val,pair)]
    if not actionable:return generated
    return [c for c in generated if any(broader(c,b) for b in actionable)]

def order(c):return (c['complexity'],c['created'],-len(c['support']),c['mi'],c['form'])

def distinct_cells(eligible,c,competitors):
    narrow=[region(b) for b in competitors if broader(c,b)]
    return sorted(eligible,key=lambda q:(-sum(q[0] not in r for r in narrow),-min(sum(cv.FEATURE[q[0]]!=cv.FEATURE[j]) for j in c['support']),q[0]))
