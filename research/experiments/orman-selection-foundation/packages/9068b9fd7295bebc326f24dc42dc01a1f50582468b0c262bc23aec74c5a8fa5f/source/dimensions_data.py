"""Question-paired group scopes with implicit and explicit relation evidence.
Explicit labels are source *text*, not supplied structured attributes at inference.
The two questions in each training case share the same world; no gold count at inference.
"""
import random
from domain_data import ENTITIES,VALUES
from night_extra import bank as original_bank,group_row
from probe_bank import candidates,tokens,norm
from scope_data import paired_case
REL=('renk','fiyat','yer','sahip')
PRED=(('Renkleri sırayla söyle','Fiyatları sırayla söyle','Yerleri sırayla söyle','Sahipleri sırayla söyle'),('Renkleri baştan sona say','Ücretleri baştan sona say','Konumları baştan sona say','Kimlerde olduklarını baştan sona say'))

def explicit_row(cid,items,chosen,style=0,group=True):
    r=items[chosen[0]][2];assert all(items[j][2]==r for j in chosen)
    if group:q=PRED[style][r]+'?'
    else:
        assert len(chosen)==1
        o,inf,r,v=items[chosen[0]];q=inf+' '+(('rengi','fiyatı','yeri','sahibi'),('tonu','bedeli','konumu','sorumlusu'))[style][r]+' nedir?'
    turns=[dict(role='user',text=' '.join(f'{o} {REL[r]} {v}.' for o,_,r,v in items)),dict(role='user',text=q)]
    w,sp,v=candidates(turns);start=len(w)-len(tokens(q))
    # Source anchors for group scope; explicit single-question oracle anchor is in the question.
    pos=[1+3*j for j in chosen] if group else [start]
    target=[[sp.index((3+3*j,3+3*j))] for j in chosen]
    assert all(norm(w[3+3*j])==norm(items[j][3]) for j in chosen)
    return dict(id=cid,turns=turns,words=w,spans=sp,values=v,target=target,focus_positions=pos,active_indices=[t[0] for t in target],stale_indices=[],hold=None,operand=False,world_knowledge=False,partial=False,group='dimensions',relation=None)

def items_for(rng,lex,rels,multi=False):
    rels=list(rels);rng.shuffle(rels)
    if multi:
        # Reject duplicate entity-attribute pairs. Each entity occurs in two separate facts.
        assert len(rels)==10 and max(rels.count(r) for r in set(rels))<=5
        while any(rels[i]==rels[i+1] for i in range(0,10,2)):rng.shuffle(rels)
        ents=[e for e in rng.sample(ENTITIES[lex],5) for _ in range(2)]
    else:ents=rng.sample(ENTITIES[lex],len(rels))
    pools=[rng.sample(list(v),10) for v in VALUES[lex]];counts=[0]*4;items=[]
    for (o,inf),r in zip(ents,rels):
        items.append((o,inf,r,pools[r][counts[r]]));counts[r]+=1
    rng.shuffle(items)
    return items

def case(rng,cid,lex,style,counts,relations,explicit=False,multi=False):
    items=items_for(rng,lex,[r for r,n in zip(relations,counts) for _ in range(n)],multi)
    row=explicit_row if explicit else group_row
    rows={};singles={}
    for r,k in zip(relations,counts):
        chosen=[j for j,item in enumerate(items) if item[2]==r]
        rows[k]=row(f'{cid}-{k}',items,chosen,style,True)
        singles[k]=[row(f'{cid}-{k}-single-{j}',items,[p],style,False) for j,p in enumerate(chosen)]
    key=tuple(sorted((o,r,v) for o,_,r,v in items))
    return dict(id=cid,key=(key,),rows=rows,singles_by_arity=singles,reverse={})

def bank(seed,variation='base',train_n=480,test_n=64):
    assert variation=='base'
    out=original_bank(seed,'extra','groups',train_n,test_n)
    rng=random.Random(seed+551239);cs=[]
    for i in range(train_n):
        c=case(rng,f'train-{i}',0,0,(1,2,3,4),rng.sample(range(4),4),explicit=i%2==1,multi=i%4==3)
        c['rows']={k:c['rows'][k] for k in (1,2)};c['singles_by_arity']={};cs.append(c)
    out['train']=cs
    for split,explicit,multi in [('contrast',False,False),('explicit_contrast',True,False),('multi_property',True,True)]:
        rng=random.Random(seed+972341+len(out)*100003)
        out[split]=[case(rng,f'{split}-{i}',0,i%2,(1,2,3,4),rng.sample(range(4),4),explicit,multi) for i in range(test_n)]
    for split,lex,style in [('explicit',0,0),('explicit_new_words',1,0)]:
        rng=random.Random(seed+72381+len(out)*100003);cs=[]
        for i in range(test_n):
            rows={};singles={};keys=[]
            for k in (1,2,3,5,10):
                r=i%4;rels=[r]*k+[rng.choice([j for j in range(4) if j!=r]) for _ in range(10-k)]
                items=items_for(rng,lex,rels);chosen=[j for j,item in enumerate(items) if item[2]==r]
                rows[k]=explicit_row(f'{split}-{i}-{k}',items,chosen,style,True)
                singles[k]=[explicit_row(f'{split}-{i}-{k}-single-{j}',items,[p],style,False) for j,p in enumerate(chosen)]
                keys.append(tuple(sorted((o,r,v) for o,_,r,v in items)))
            cs.append(dict(id=f'{split}-{i}',key=tuple(keys),rows=rows,singles_by_arity=singles,reverse={}))
        out[split]=cs
    keys=[key for cs in out.values() for c in cs for key in c['key']];assert len(keys)==len(set(keys))
    return out

def scope_counts(predicted,gold):
    p=set(predicted);g=set(gold);return len(p&g),len(p-g),len(g-p)

def scope_f1(tp,fp,fn):return 2*tp/max(2*tp+fp+fn,1)
