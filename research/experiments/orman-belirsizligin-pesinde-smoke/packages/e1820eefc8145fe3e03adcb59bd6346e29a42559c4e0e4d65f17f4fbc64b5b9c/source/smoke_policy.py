"""Diagnostic candidate and validation policy; never mutates Brain.
Only train reports, declared geometry, and accessible validation keys enter planning.
"""
import collections
import lifetime_policy as r2
import numpy as np

def candidates(rows,root,explore):
    votes=r2.consensus(rows); base=r2.CMAT[root]
    groups=collections.defaultdict(set)
    for i,y in votes.items():
        if y!=base[i]:groups[int(r2.F[i]),int(y^base[i])].add(i)
    normal=r2.generate(rows,(),root); out=[]
    for (f,delta),support in sorted(groups.items()):
        full=[c for c in normal if c['form']==f and c['delta']==delta and set(c['support'])==support and c['complexity']==1]
        if full:
            out.extend(dict(c,missing=[]) for c in full);continue
        if not explore or len(support)<2:continue
        for mi,m in enumerate(r2.MASKS):
            if sum(v!=-1 for v in m)!=1:continue
            inside={i for i in votes if r2.F[i]==f and r2.MATCH[mi,i]}
            if inside!=support:continue
            missing=[d for d,v in enumerate(m) if v==-1 and len({int(r2.FEATURE[i,d]) for i in support})<2]
            if len(missing)!=1:continue
            out.append(dict(root=int(root),form=f,mi=mi,mask=list(m),delta=delta,support=sorted(support),complexity=1,missing=missing))
    # Ambiguous families are deliberately blocked; no validation-based model selection.
    by=collections.defaultdict(list)
    for c in out:by[c['form'],c['delta']].append(c)
    return [cc[0] for _,cc in sorted(by.items()) if len(cc)==1], [list(k) for k,cc in by.items() if len(cc)>1]

def plan(c,val,keys,age,used):
    pool=[i for i in sorted(set(val)-set(used)) if i in r2.region(c)]
    if c['missing']:
        d=c['missing'][0]; v=int(r2.FEATURE[c['support'][0],d]);pool=[i for i in pool if int(r2.FEATURE[i,d])!=v]
    pool=[i for i in pool if sum((i,z) in keys for z in range(r2.NS))>=2]
    pool.sort(key=lambda i:(-min(int(np.sum(r2.FEATURE[i]!=r2.FEATURE[j])) for j in c['support']),i))
    if len(pool)<2:return None
    return [dict(cell=i,source_order=[z for z in [(i+age+k)%r2.NS for k in range(r2.NS)] if (i,z) in keys],expected=int(r2.CMAT[c['root'],i]^c['delta'])) for i in pool[:2]]

def validate(plan,query,arbiter,budget):
    """Single immutable transaction. Third source only on disagreement, never re-query.
    All observed cells quarantined against other candidates even on inconclusive.
    """
    checks=[];used=0
    if plan is None or budget<4:return 'blocked',checks,used
    for pos,q in enumerate(plan):
        i=q['cell'];zz=q['source_order'];expected=q['expected'];ans=[];sources=[]
        for z in zz[:2]:ans.append(int(query(i,z)));sources.append(z);used+=1
        if arbiter and ans[0]!=ans[1] and len(zz)>2 and budget-used>=1+2*(len(plan)-pos-1):
            z=zz[2];ans.append(int(query(i,z)));sources.append(z);used+=1
        y,n=collections.Counter(ans).most_common(1)[0]
        state='pass' if n>=2 and y==expected else 'falsified' if n>=2 else 'inconclusive'
        checks.append(dict(cell=i,expected=expected,sources=sources,answers=ans,state=state))
    status='falsified' if any(q['state']=='falsified' for q in checks) else 'pass' if all(q['state']=='pass' for q in checks) else 'inconclusive'
    return status,checks,used
