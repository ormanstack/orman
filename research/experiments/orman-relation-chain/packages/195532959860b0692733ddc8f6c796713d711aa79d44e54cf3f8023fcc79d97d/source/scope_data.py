"""Controlled scope questions. All held-out worlds are shared by all arms.
Only paired training uses two predicates about the same world; no gold at inference.
"""
import random
from domain_data import ENTITIES,VALUES
from night_extra import bank as original_bank,group_row

def paired_case(rng,cid,lex,style,counts,relations):
    ents=rng.sample(ENTITIES[lex],10);rels=[r for r,n in zip(relations,counts) for _ in range(n)];rng.shuffle(rels)
    pools=[rng.sample(list(v),10) for v in VALUES[lex]];used=[0]*4;items=[]
    for (o,inf),r in zip(ents,rels):
        items.append((o,inf,r,pools[r][used[r]]));used[r]+=1
    rows={};singles={}
    for r,k in zip(relations,counts):
        chosen=[j for j,item in enumerate(items) if item[2]==r]
        rows[k]=group_row(f'{cid}-{k}',items,chosen,style,True)
        singles[k]=[group_row(f'{cid}-{k}-single-{j}',items,[p],style,False) for j,p in enumerate(chosen)]
    key=tuple(sorted((o,r,v) for o,_,r,v in items))
    return dict(id=cid,key=(key,),rows=rows,singles_by_arity=singles,reverse={})

def bank(seed,variation='base',train_n=480,test_n=64):
    # Reuse held-out generator, but train all arms on matched relation-count worlds.
    # Same first world and independent second world drawn for every arm.
    # PAIR uses two questions on the first world; base uses one from each.
    out=original_bank(seed,'extra','groups',train_n,test_n)
    rng=random.Random(seed+551239);cases=[]
    for i in range(train_n):
        c=paired_case(rng,f'train-{i}-a',0,0,(1,2,3,4),rng.sample(range(4),4))
        d=paired_case(rng,f'train-{i}-b',0,0,(1,2,3,4),rng.sample(range(4),4))
        rows={1:c['rows'][1],2:(c if variation=='paired' else d)['rows'][2]}
        keys=c['key'] if variation=='paired' else c['key']+d['key']
        cases.append(dict(id=f'train-{i}',key=keys,rows=rows,singles_by_arity={},reverse={}))
    out['train']=cases
    # Contrast test: ask four different predicates of the exact same 10 facts.
    # Both counts and relations vary; compare full joint success within each world.
    rng=random.Random(seed+972341)
    out['contrast']=[paired_case(rng,f'contrast-{i}',0,i%2,(1,2,3,4),rng.sample(range(4),4)) for i in range(test_n)]
    all_keys=[key for cs in out.values() for c in cs for key in c['key']];assert len(all_keys)==len(set(all_keys))
    return out
