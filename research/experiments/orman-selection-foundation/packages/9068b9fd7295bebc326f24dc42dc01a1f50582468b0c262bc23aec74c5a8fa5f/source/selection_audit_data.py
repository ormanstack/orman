"""Smoke: paired layout and equal-budget old-world replay, no rules at inference."""
import random
from boundaries_data import banks as boundary_banks
from world_data import banks as world_banks
ARMS={'A':(False,False),'B':(True,False),'C':(False,True),'D':(True,True)}
NAT=600; PRE=480; BATCH=8; SEEDS=(42,); STEPS=3*PRE+NAT+NAT//2

def banks(seed=2026120618):
    boundary,dev,held,meta=boundary_banks(seed)
    old,old_held,_=world_banks(2026120609)
    new=boundary['D']; previous=old['D']; rng=random.Random(2026120620)
    replace=sorted(rng.sample(range(480),240)); old_positions=rng.sample(range(480),240)
    mixed=list(new)
    for p,q in zip(replace,old_positions):mixed[2*p:2*p+2]=previous[2*q:2*q+2]
    shared=[p for p in range(480) if p not in replace and new[2*p]['group']!='meaning-world']
    probe=[new[2*p+j] for p in shared[:32] for j in (0,1)]
    assert len(probe)==64
    train={a:mixed if mix else new for a,(_,mix) in ARMS.items()}
    contexts=lambda rows:{r['turns'][0]['text'] for r in rows}
    held_contexts=set().union(*(contexts(v) for v in list(held.values())+list(old_held.values())+list(dev.values())))
    assert all(not (contexts(v)&held_contexts) for v in train.values())
    meta.update(smoke=True,replace_pairs=replace,old_pairs=old_positions,train_probe_rows=len(probe),arms={k:list(v) for k,v in ARMS.items()})
    return train,dev,held,meta,probe
