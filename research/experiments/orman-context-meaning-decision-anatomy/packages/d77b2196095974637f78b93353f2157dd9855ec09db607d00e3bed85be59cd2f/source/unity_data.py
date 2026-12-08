"""Controlled 2/3-answer training, crossed with diversity/consistency.
All pairing, parsing and order annotations are training/evaluation only.
"""
import random
import numpy as np
from synthesis_data import bank as previous_bank, training as previous_training, schedule, mapping_key, rephrase, EXPANSION, EXPANSION_JOINS
from composition_data import context, make_row, KNOWN, NOVEL
from language_data import transform
from syntax_focus_data import rewrite, PATTERNS, JOINS
ARMS={'M':'Karışık kontrol · ikili', 'W':'Geniş anlatım · ikili', 'V':'Geniş + tutarlılık · ikili', 'MT':'Karışık kontrol · üçlü', 'WT':'Geniş anlatım · üçlü', 'VT':'Geniş + tutarlılık · üçlü'}
HELD=(('renk kaydını söyle','bedel kaydını söyle'),('hangi renk belirtilmiş','hangi ücret belirtilmiş'),('renk hanesinde ne var','fiyat hanesinde ne var'))
HELD_JOINS=('; bununla beraber ', ', ardından ', ' ve ayrıca ')

def training(cases,arm):
    return previous_training(cases,'M' if arm in ('M','MT') else 'V')

def triple_training(cases,arm):
    left=[];right=[]
    rng=random.Random(2026120531)
    for i,c in enumerate(cases):
        facts=c['rows'][0]['turns'][0]['text'];props=dict(mapping_key(facts));qs=[]
        for r in c['rows'][:2]:
            o,p=r['turns'][-1]['text'].rstrip('?').split(' ',1);assert p in ('ne renk','kaç lira');qs.append((o,'color' if p=='ne renk' else 'price'))
        qs.append(rng.choice([k for k in props if k not in qs]));rng.shuffle(qs)
        base=[make_row(c['id'],'train',kind,facts,queries,props,False) for kind,queries in zip(('triple-a','triple-b','triple-c','triple-abc'),([qs[0]],[qs[1]],[qs[2]],qs))]
        left.extend(transform(r,style=(i//3)%3) for r in base)
        wide=arm not in ('M','MT') and i%2==0
        if wide:
            patterns=EXPANSION;a=(i//2)%len(patterns);b=(i//6+1)%len(patterns);join=EXPANSION_JOINS[(i//4)%len(EXPANSION_JOINS)]
            styles=(a,b,(a+b+1)%len(patterns));right.extend(rephrase(r,s,join,patterns) for r,s in zip(base,([styles[0]],[styles[1]],[styles[2]],styles)))
        else:
            a=(i//3)%len(PATTERNS);b=(i//7+1)%len(PATTERNS);join=JOINS[(i//5)%len(JOINS)]
            styles=(a,b,(a+b+1)%len(PATTERNS));right.extend(rewrite(r,s,join) for r,s in zip(base,([styles[0]],[styles[1]],[styles[2]],styles)))
    return left+right

def bank():
    data=previous_bank();seen={mapping_key(c['rows'][0]['turns'][0]['text']) for cs in data.values() for c in cs};rng=random.Random(2026120532)
    for group,lex in [('synthesis_unity_fresh',KNOWN),('synthesis_unity_fresh_words',NOVEL)]:
        cases=[]
        for i in range(48):
            while True:
                _,props,facts=context(rng,lex);key=tuple(sorted(props.items()))
                if key not in seen:seen.add(key);break
            a,b,c=rng.sample(list(props),3);cid=f'{group}-{i:03}'
            styles=tuple((i+j)%len(HELD) for j in range(3));join=HELD_JOINS[(i//3)%len(HELD_JOINS)]
            queries=([a],[b],[a,b],[b,a],[a,b,c],[c,b,a]);forms=([styles[0]],[styles[1]],styles[:2],styles[:2][::-1],styles,styles[::-1]);kinds=('one1','one2','both12','both21','triple123','triple321')
            rr=[rephrase(make_row(cid,group,k,facts,q,props,False),s,join,HELD) for k,q,s in zip(kinds,queries,forms)]
            cases.append(dict(id=cid,family='fresh',rows=rr[:4],triples=rr[4:]))
        data[group]=cases
    return data
