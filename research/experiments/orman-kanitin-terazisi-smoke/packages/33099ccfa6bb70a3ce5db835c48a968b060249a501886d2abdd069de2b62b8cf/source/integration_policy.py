"""R2 continuation adapter. No truth, exam IDs or unseen answers enter the policy."""
import lifetime_policy as r2
import release_policy as rp
import quarantine_policy as qp
import root_repair as rr
import numpy as np

ARMS=('control','shadow','scoped','combined')
def visit(state,prior,available,teacher,train,val,age,budget,arm):
    ts=set(train);vs=set(val);assert not ts&vs
    shadow=arm in ('shadow','combined'); scoped=arm in ('scoped','combined')
    old_ledger=state.get('shadow_ledger',{});blocked=set(old_ledger.get('shadow_cells',[])) if shadow else set()
    access={q:v for q,v in available.items() if q[0] not in blocked}
    n,events=r2.night_step(state,prior,access,teacher,train,val,'combined',age,soft_freeze=True,coverage=True,queue_focus=True,anchor_mode='anchor_bf',ordinary_budget=budget,gate_focus=True)
    # R2 returns tuple-valued evidence rows; normalize at the JSON state boundary.
    # Downstream isolation checks compare canonical snapshots, not Python container types.
    n=r2.snapshot(n)
    root_changed=(state.get('root'),state.get('root_since'))!=(n.get('root'),n.get('root_since'))
    if root_changed:
        n.pop('shadow_ledger',None);n.pop('repair_quarantine',None);blocked=set()
    details={'release':{'reason':'disabled','cost':0},'quarantine':None,'root_changed':root_changed}
    if shadow and n.get('root') is not None:
        ledger=n.setdefault('shadow_ledger',{'shadow_cells':[],'ordinary_cells':[]})
        # Existing R2 validation remains untouched except for cells consumed by a new shadow transaction.
        # Shadow must use fresh cells even relative to historical validation; no retry on other masks.
        ledger['ordinary_cells']=sorted(set(ledger['ordinary_cells'])|rr.prior_validation_cells(n,vs)|{e['cell'] for e in events if e['type']=='ordinary' and e['cell'] in vs})
        used={(e['cell'],e['source']) for e in events if e['type']=='ordinary'}
        before_val=sum(i in vs for i,z in used);remaining=16-before_val
        if n.get('freeze_since') is not None:
            reserved=set(ledger['ordinary_cells'])|set(ledger['shadow_cells']);keys={q for q in access if q not in used and q[0] in vs and q[0] not in reserved}
            shadow_events=[]
            def query(i,z):
                assert (i,z) in keys and (i,z) not in used
                used.add((i,z));y=access[i,z][1];shadow_events.append(dict(type='ordinary',cell=i,source=z,answer=y,shadow=True));return y
            trial,detail=rp.attempt(n,ts,vs,keys,query,age,age,'atomic',budget=remaining,used_cells=reserved)
            assert len(shadow_events)==detail['cost']<=remaining
            assert not any(e['cell'] in ts for e in shadow_events)
            trial['shadow_ledger']=dict(ordinary_cells=ledger['ordinary_cells'],shadow_cells=sorted(set(ledger['shadow_cells'])|{e['cell'] for e in shadow_events}))
            n=trial;events+=shadow_events;details['release']=detail
    if scoped and n.get('root') is not None:
        rows=rr.observed(n,ts)
        # Only training observations. Avoid diagnosing immediately on a newly admitted root's empty epoch.
        if len(r2.consensus(rows))>=4:
            d=qp.diagnosis(n,rows);n=qp.apply(n,d,'scoped',age);details['quarantine']=d
    assert sum(e['type']=='ordinary' and e['cell'] in ts for e in events)<=budget
    assert sum(e['type']=='ordinary' and e['cell'] in vs for e in events)<=16
    assert sum(e['type']=='teacher' for e in events)<=6
    assert len({(e['cell'],e['source']) for e in events if e['type']=='ordinary'})==sum(e['type']=='ordinary' for e in events)
    assert len(n.get('shadow_ledger',{}).get('shadow_cells',[]))<=len(vs)
    return n,events,details
