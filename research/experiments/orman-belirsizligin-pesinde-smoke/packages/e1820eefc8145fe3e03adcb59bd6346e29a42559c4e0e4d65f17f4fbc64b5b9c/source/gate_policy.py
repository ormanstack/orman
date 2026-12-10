"""Outcome-blind completion of the existing independent-witness gate.
Does not change thresholds or the concept scheduler; same query rights.
"""
import numpy as np
from life_core import F, CMAT, NS, consensus, unique_latest

def select(s,rows,newrows,left,a,scores,trainset):
    if not left:return None,'empty'
    fallback=lambda: max(left,key=lambda q:(scores[q],-q[0],-q[1]))
    frozen=s.get('freeze_since') is not None
    candidate=int(a['root'].argmax()) if s['root'] is None or frozen else int(s['root'])
    # Early exploration remains MI-driven until the leading class has a plausible lead.
    if a['root'][candidate]<.65:return fallback(),'mi'
    forms=set(range(4)) if s['root'] is None or frozen else set(range(4))-set(s['base_forms'])
    pool=set(trainset)
    # rows may also contain independent validation; exclude validation cells via supplied train pool below.
    rr=[r for r in unique_latest(rows) if r[0] in pool]
    votes=consensus(rr); seen={}
    for i,y,z,e in rr:seen.setdefault(i,{})[z]=y
    counts={f:sum(int(F[i])==f and y==CMAT[candidate,i] for i,y in votes.items()) for f in forms}
    # Prefer completion of an unresolved, agreeing one-source observation. New pairs only where needed.
    choices=[]
    for i,z in left:
        f=int(F[i]);v=seen.get(i,{})
        if f not in forms or counts[f]>=2 or z in v or i in votes:continue
        if v and not all(y==CMAT[candidate,i] for y in v.values()):continue
        if not v and len({zz for j,zz in left if j==i})<2:continue
        choices.append(((bool(v),counts[f],float(scores[i,z]),-i,-z),(i,z),'complete' if v else 'start_pair'))
    if choices:
        _,q,reason=max(choices);return q,reason
    return fallback(),'mi'
