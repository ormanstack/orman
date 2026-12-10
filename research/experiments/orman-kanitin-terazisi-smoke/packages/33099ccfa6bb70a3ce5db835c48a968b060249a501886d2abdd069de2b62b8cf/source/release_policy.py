"""Isolated state transition prototype. Not wired into R2 night_step.
No oracle, exam coordinates or validation labels enter candidate generation.
"""
import copy
import numpy as np
import lifetime_policy as r2
import anchor_policy as ap
import brake_execution as bx
import smoke_policy as sp


def attempt(s, train, val, keys, query, night, age, arm, budget=16, used_cells=()):
    old=r2.snapshot(s); before=r2.snapshot(s); records=[]; cost=0
    def done(reason, state=None, **extra):
        assert s==before
        return (old if state is None else state),dict(reason=reason,records=records,cost=cost,**extra)
    if old.get('freeze_since') is None or old.get('root') is None:
        return done('not_frozen')
    if set(train)&set(val):return done('split_overlap')
    rows=r2.unique_latest([r for r in old['freeze_evidence'] if r[0] in train and r[3]//1000>=old['freeze_since']])
    p,_=r2.predict_brain(old); votes=r2.consensus(rows); bad={i for i,y in votes.items() if y!=p[i]}
    bf,alt=ap.evidence(old,rows)
    if not bf<1:return done('root_not_supported',bf=bf)
    if not bad:return done('no_conflicts',bf=bf)
    cs,amb=sp.candidates(rows,old['root'],True)
    if amb:return done('ambiguous_family',bf=bf)
    # Precommit plans for every family using only observed training and input geometry.
    plans=[]; reserved=set(used_cells); covered=set(); existing={int(i) for c in old['patches'] for i in r2.region(c)}
    for c in cs:
        ix=set(map(int,r2.region(c)))
        if ix&existing or ix&covered:return done('overlap',bf=bf)
        if any(votes[i]!=(int(r2.CMAT[old['root'],i])^c['delta']) for i in ix&set(votes)):
            return done('training_collision',bf=bf)
        plan=sp.plan(c,val,keys,age,reserved)
        if plan is None:return done('blocked_access',bf=bf)
        reserved.update(q['cell'] for q in plan);covered.update(ix);plans.append((c,plan))
    if not plans or not bad<=covered:return done('unexplained_conflicts',bf=bf)
    # Must account for original freeze triggers, not just today's conflicts.
    if any(i not in votes or (votes[i]!=p[i] and i not in covered) for i in old['freeze_cells']):
        return done('unresolved_trigger',bf=bf)
    stable=[int(i) for i,y in votes.items() if i not in covered|existing and y==p[i] and float(alt@(r2.CMAT[:,i]!=y))>=.25]
    if not stable:return done('no_discriminating_current_anchor',bf=bf)
    if 4*len(plans)>budget:return done('budget',bf=bf)
    if arm=='frozen':return done('control_frozen',bf=bf)
    used=set()
    def read(i,z):
        assert i in val and i not in train and (i,z) in keys and (i,z) not in used
        used.add((i,z));return query(i,z)
    for c,plan in plans:
        status,checks,n=sp.validate(plan,read,True,budget-cost-4*(len(plans)-len(records)-1));cost+=n
        records.append(dict(candidate=c,plan=plan,status=status,checks=checks))
    if any(r['status']!='pass' for r in records):return done('validation_not_complete',bf=bf,stable=stable)
    if arm=='shadow':return done('shadow_only',bf=bf,stable=stable)
    # All writes go into one copy, published only after invariant checks.
    trial=r2.snapshot(old)
    for rr in records:
        c=rr['candidate'];trial['patches'].append(dict(c,admitted=age,checks=rr['checks']))
        for q in rr['checks']:trial['anchors'][str(q['cell'])]=q['expected']
    trial['freeze_since']=None;trial['freeze_cells']=[];trial['freeze_evidence']=[]
    trial['anchor_memory']={str(i):y for i,y in old.get('anchor_memory',{}).items() if int(i) not in covered}
    trial['pending']=[c for c in old['pending'] if not set(map(int,r2.region(c)))&covered]
    pp,oo=r2.predict_brain(trial)
    if any(not oo[int(i)] or int(pp[int(i)])!=y for i,y in old['anchors'].items()):return done('old_patch_anchor_conflict',bf=bf)
    if any(int(pp[i])!=y for i,y in votes.items()):return done('current_consensus_conflict',bf=bf)
    # Preserve old base permissions; never create new base guards or forms here.
    if trial['guards']!=old['guards'] or trial['base_forms']!=old['base_forms'] or trial['root']!=old['root']:return done('base_permission_change',bf=bf)
    trial['version']+=1;trial['journal'].append(dict(night=age,op='atomic_shadow_release',patches=[r['candidate'] for r in records],checks=[r['checks'] for r in records],bf=bf,stable=stable,freeze_since=old['freeze_since']))
    assert r2.snapshot(trial)==trial and cost<=budget
    return done('released',trial,bf=bf,stable=stable)
