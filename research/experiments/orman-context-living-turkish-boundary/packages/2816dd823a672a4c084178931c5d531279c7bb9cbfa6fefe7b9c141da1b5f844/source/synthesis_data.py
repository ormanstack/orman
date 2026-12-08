"""Grouped single/composed and paraphrased questions. All annotations offline."""
import random
import numpy as np
from equivalence_data import bank as prior_bank, training as prior_training
from composition_data import context, make_row, KNOWN, NOVEL
from probe_bank import candidates, tokens, norm
ARMS={
 'B':'Dar anlatım kontrolü', 'M':'Karışık anlatım kontrolü',
 'E':'Karışım + eşanlam tutarlılığı', 'C':'Karışım + birleşim tutarlılığı',
 'X':'Karışım + iki tutarlılık', 'V':'İki tutarlılık + geniş anlatım',
}
# Training-only wording, never used by the fresh evaluation generator.
EXPANSION=(('rengini belirt','satış tutarını belirt'),('renk bilgisi nedir','fiyat bilgisi nedir'),('hangi renkte olduğunu söyle','kaç liraya satıldığını söyle'),('için renk ne','için bedel ne'),('rengi hakkında ne biliyoruz','fiyatı hakkında ne biliyoruz'))
EXPANSION_JOINS=(' ve ayrıca ', '; sonra ', ', bir de ', ' ve ')
# Held-out combinations of question wording, not used in training by this module.
HELD=(('için kaydedilen renk ne','için kaydedilen ücret ne'),('renk olarak ne geçiyor','tutar olarak ne geçiyor'),('renk kaydını aktar','ücret kaydını aktar'),('hangi renk olarak yazılmış','hangi tutar olarak yazılmış'))
HELD_JOINS=('; üstüne ', '; ardından ', ' ve ayrıca ')

def rebuild(r, text):
    turns=[dict(t) for t in r['turns']];turns[-1]['text']=text
    w,sp,v=candidates(turns);start=len(w)-len(tokens(text));targets=[]
    for t in r['target']:
        hits=[i for i,value in enumerate(v) if i and sp[i][1]<start and norm(value)==norm(r['values'][t[0]])]
        assert len(hits)==1,(r['id'],text,hits)
        targets.append(hits)
    return dict(r,turns=turns,words=w,spans=sp,values=v,target=targets,active_indices=[t[0] for t in targets])

def rephrase(r,styles,join,patterns):
    clauses=r['turns'][-1]['text'].rstrip('?').split(' ve ');out=[]
    assert len(clauses)==len(styles)
    for clause,style in zip(clauses,styles):
        o,p=clause.split(' ',1);assert p in ('ne renk','kaç lira')
        out.append(o+' '+patterns[style][int(p=='kaç lira')])
    return rebuild(r,join.join(out)+'?')

def training(cases,arm):
    if arm=='B':return prior_training(cases,'B')
    rows=prior_training(cases,'M')
    if arm!='V':return rows
    # Expand second views on half the contexts, retaining other narrow/broad pairs.
    n=4*len(cases);right=rows[n:]
    for i,c in enumerate(cases):
        if i%2==0:
            a=(i//2)%len(EXPANSION);b=(i//6+1)%len(EXPANSION);join=EXPANSION_JOINS[(i//4)%len(EXPANSION_JOINS)]
            right[4*i:4*i+4]=[rephrase(r,s,join,EXPANSION) for r,s in zip(c['rows'],([a],[b],[a,b],[b,a]))]
    return rows[:n]+right

def schedule(seed,ncases,steps):
    rng=np.random.default_rng(seed+54321)
    # Four questions about the same facts: one A, one B, A+B, B+A; two views.
    first=4*rng.integers(ncases,size=(steps,1))+np.arange(4)[None,:]
    return np.concatenate([first,first+4*ncases],axis=1)

def mapping_key(facts):
    # Only generated facts, never used at inference. Last explicit correction wins.
    props={}
    for fact in facts.split('.'):
        words=fact.strip().removeprefix('Düzeltme: ').split()
        if not words:continue
        assert len(words)==3 and words[-1] in ('renkte','lira'),words
        props[(words[0],'color' if words[-1]=='renkte' else 'price')]=words[1]
    return tuple(sorted(props.items()))

def bank():
    data=prior_bank(); seen={mapping_key(c['rows'][0]['turns'][0]['text']) for cs in data.values() for c in cs}
    rng=random.Random(2026120517)
    for group,lex in [('synthesis_fresh',KNOWN),('synthesis_fresh_words',NOVEL)]:
        cases=[]
        for i in range(48):
            while True:
                (a,b),props,facts=context(rng,lex);key=tuple(sorted(props.items()))
                if key not in seen:seen.add(key);break
            # Mix same-entity, same-property and cross-property, including held-out compositions.
            first,second=[((a,'color'),(a,'price')),((a,'color'),(b,'color')),((a,'price'),(b,'price')),((a,'color'),(b,'price'))][i%4]
            if rng.random()<.5:first,second=second,first
            third=rng.choice([k for k in props if k not in (first,second)])
            cid=f'{group}-{i:03}';styles=((i//4)%len(HELD),(i//7+1)%len(HELD));join=HELD_JOINS[i%len(HELD_JOINS)]
            base=[make_row(cid,group,k,facts,qs,props,False) for k,qs in [('one1',[first]),('one2',[second]),('both12',[first,second]),('both21',[second,first])]]
            rows=[rephrase(r,s,join,HELD) for r,s in zip(base,([styles[0]],[styles[1]],styles,styles[::-1]))]
            # New three-answer diagnostic in a familiar short syntax; not taught by the synthetic bank.
            triples=[make_row(cid,group,k,facts,qs,props,False) for k,qs in [('triple123',[first,second,third]),('triple321',[third,second,first])]]
            cases.append(dict(id=cid,family='fresh',rows=rows,triples=triples))
        data[group]=cases
    return data
