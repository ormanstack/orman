"""Matched 2x2 experiment: reverse triple order across views, split source over turns.
All transformations are offline; inference unchanged. Held flat/split views share mappings by design.
"""
import random
from balance_data import bank as previous_bank, training as previous_training, triple_training as previous_triple, mapping_key, schedule
from composition_data import context, make_row, KNOWN, NOVEL
from synthesis_data import rephrase
from probe_bank import candidates, tokens, norm
from syntax_focus_data import focus_arrays
ARMS={'HF':'Kontrol · %50 üçlü + odak','R':'Ters üçlü sıra','T':'Dağıtılmış konuşma','RT':'Ters sıra + dağıtılmış konuşma'}
RATIO={a:2 for a in ARMS}
def is_triple(arm,j):return j%4 in (1,3)
HELD=(('hangi renkte kayıtlı','hangi fiyattan kayıtlı'),('rengine dair ne yazıyor','ücretine dair ne yazıyor'),('rengini hatırlat','fiyatını hatırlat'))
JOINS=(' ve ', '; bir de ', ', bununla birlikte ')
def retarget(row,turns,order=None,clauses=None):
    order=list(range(len(row['target']))) if order is None else order
    w,sp,v=candidates(turns); start=len(w)-len(tokens(turns[-1]['text'])); targets=[]
    for j in order:
        old=row['values'][row['target'][j][0]]
        hit=[i for i,val in enumerate(v) if i and sp[i][1]<start and norm(val)==norm(old)]
        assert len(hit)==1,(row['id'],old,hit)
        targets.append(hit)
    out=dict(row,turns=turns,words=w,spans=sp,values=v,target=targets,active_indices=[t[0] for t in targets],stale_indices=[])
    if clauses is not None:out['clauses']=clauses
    return out

def split_source(row):
    turns=[dict(t) for t in row['turns']]; facts=turns[0]['text']; parts=[x.strip()+'.' for x in facts.split('.') if x.strip()]; assert len(parts)>=4
    # Keep chronological correction and fact order. Existing assistant acknowledgment remains.
    turns=[dict(role='user',text=' '.join(parts[:2])),dict(role='assistant',text='Peki.'),dict(role='user',text=' '.join(parts[2:]))]+turns[1:]
    return retarget(row,turns)

def reverse_triple(row):
    clauses=row['clauses']; assert len(clauses)==3
    # Reuse precisely the original separators (no new vocabulary from this factor).
    text=row['turns'][-1]['text']; a,b,c=clauses; assert text.startswith(a) and text.endswith(c+'?')
    middle=text[len(a):len(text)-len(c)-1]; j=middle.index(b); sep1=middle[:j]; sep2=middle[j+len(b):]; assert sep1 and sep2
    new=list(reversed(clauses)); turns=[dict(t) for t in row['turns']]; turns[-1]['text']=new[0]+sep1+new[1]+sep2+new[2]+'?'
    return retarget(row,turns,[2,1,0],new)

def training(cases,arm):
    rows=previous_training(cases,'HF'); n=4*len(cases)
    if 'T' in arm: rows=rows[:n]+[split_source(r) for r in rows[n:]]
    return rows

def triple_training(cases,arm):
    rows=previous_triple(cases,'HF');n=4*len(cases)
    if 'R' in arm:rows=rows[:n]+[reverse_triple(r) if i%4==3 else r for i,r in enumerate(rows[n:])]
    if 'T' in arm:rows=rows[:n]+[split_source(r) for r in rows[n:]]
    return rows

def bank():
    data=previous_bank(); seen={mapping_key(c['rows'][0]['turns'][0]['text']) for cs in data.values() for c in cs}; rng=random.Random(2026120601)
    for suffix,lex in [('known',KNOWN),('words',NOVEL)]:
        flat=[];split=[]; group='synthesis_conversation_flat_'+suffix
        for i in range(48):
            while True:
                _,props,facts=context(rng,lex); key=tuple(sorted(props.items()))
                if key not in seen:seen.add(key);break
            a,b,c=rng.sample(list(props),3);cid=f'{group}-{i:03}';styles=tuple((i+j)%len(HELD) for j in range(3)); join=JOINS[i%3]
            qs=([a],[b],[a,b],[b,a],[a,b,c],[c,b,a]);forms=([styles[0]],[styles[1]],styles[:2],styles[:2][::-1],styles,styles[::-1]);kinds=('one1','one2','both12','both21','triple123','triple321')
            rows=[rephrase(make_row(cid,group,k,facts,q,props,False),s,join,HELD) for k,q,s in zip(kinds,qs,forms)]
            flat.append(dict(id=cid,family='fresh',rows=rows[:4],triples=rows[4:]))
            g='synthesis_conversation_split_'+suffix; ss=[dict(split_source(r),id=r['id'].replace(group,g),context_id=cid.replace(group,g),group=g) for r in rows];split.append(dict(id=cid.replace(group,g),family='fresh',rows=ss[:4],triples=ss[4:]))
        data[group]=flat;data['synthesis_conversation_split_'+suffix]=split
    return data
