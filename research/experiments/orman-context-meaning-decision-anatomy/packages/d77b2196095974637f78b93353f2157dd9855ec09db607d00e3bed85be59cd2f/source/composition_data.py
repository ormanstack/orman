"""Synthetic controlled composition; never human/Grow data. No question parsing at inference."""
import random
from probe_bank import candidates,norm,tokens
FAMILIES=('same_entity','same_property','cross_property')
GROUPS=('new_context','new_composition','new_words','new_syntax','fresh_context','fresh_composition')
KNOWN=('Kavanoz Termos Tepsi Çizme Yelek Sepet'.split(), 'lacivert bej turkuaz eflatun krem füme'.split(), '31 47 63 82 96 114'.split())
NOVEL=('Makas Sürahi Minder Panjur Kilim Bilezik'.split(), 'bordo sarı mor yeşil pembe turuncu'.split(), '137 158 172 196 213 249'.split())

def context(rng,lex):
    a,b=rng.sample(lex[0],2); c,d=rng.sample(lex[1],2); p,q=rng.sample(lex[2],2)
    props={(a,'color'):c,(b,'color'):d,(a,'price'):p,(b,'price'):q}
    facts=[f'{o} {v} renkte.' if k=='color' else f'{o} {v} lira.' for (o,k),v in props.items()];rng.shuffle(facts)
    # Half the contexts have an explicit correction, with unique current value.
    if rng.random()<.5:
        o,k=rng.choice(list(props)); old=props[o,k]; new=rng.choice([v for v in lex[1 if k=='color' else 2] if v not in props.values()]);props[o,k]=new
        facts.append(f'Düzeltme: {o} {new}'+(' renkte.' if k=='color' else ' lira.'))
    return (a,b),props,' '.join(facts)

def query(o,k,novel=False):
    if novel:return f'{o} için '+('hangi renk' if k=='color' else 'ücret ne kadar')
    return f'{o} '+('ne renk' if k=='color' else 'kaç lira')

def make_row(cid,group,kind,facts,queries,props,novel):
    qs=[query(*q,novel) for q in queries]; text=('; ayrıca '.join(qs) if novel else ' ve '.join(qs))+'?'
    turns=[dict(role='user',text=facts),dict(role='assistant',text='Anladım.'),dict(role='user',text=text)]
    w,sp,v=candidates(turns); qstart=len(w)-len(tokens(text)); targets=[]
    for q in queries:
        target=[i for i,t in enumerate(v) if i and sp[i][1]<qstart and norm(t)==norm(props[q])]
        assert len(target)==1,(cid,q,target)
        targets.append(target)
    return dict(id=f'{cid}-{kind}',context_id=cid,kind=kind,turns=turns,words=w,spans=sp,values=v,target=targets,active_indices=[t[0] for t in targets],stale_indices=[],hold=None,operand=False,world_knowledge=False,partial=False,group=group,relation=None)

def bank(extended=False,extra_equivalence=False):
    rng=random.Random(20261205);seen=set(); output={}
    for group,n in [('train',240)]+[(g,32) for g in GROUPS]+([('fresh_language',48),('fresh_language_words',48)] if extended else [])+([('equiv_fresh',48),('equiv_fresh_words',48)] if extra_equivalence else []):
        cases=[]
        for i in range(n):
            lex=NOVEL if group in ('new_words','fresh_language_words','equiv_fresh_words') else KNOWN
            while True:
                entities,props,facts=context(rng,lex)
                # Disjoint unordered fact sets, including update; no context permutation leakage.
                # Include final active mapping as well as initial assertions in identity.
                key=tuple(sorted(props.items()))
                if key not in seen:seen.add(key);break
            a,b=entities;family='cross_property' if group in ('new_composition','fresh_composition') else ('same_entity' if i%2==0 else 'same_property')
            if family=='same_entity':first,second=(a,'color'),(a,'price')
            elif family=='same_property':first,second=(a,'color' if (i//2)%2==0 else 'price'),(b,'color' if (i//2)%2==0 else 'price')
            else:first,second=(a,'color'),(b,'price')
            if rng.random()<.5:first,second=second,first
            cid=f'{group}-{i:03}';novel=group=='new_syntax'
            rows=[make_row(cid,group,k,facts,qs,props,novel) for k,qs in [('one1',[first]),('one2',[second]),('both12',[first,second]),('both21',[second,first])]]
            if group.startswith('fresh_language'):
                from language_data import transform
                rows=[transform(r,style=3 if i%2==0 else 4) for r in rows]
            if group.startswith('equiv_fresh'):
                from equivalence_data import fresh_rephrase
                rows=[fresh_rephrase(r,i%2) for r in rows]
            cases.append(dict(id=cid,family=family,rows=rows))
        output[group]=cases
    return output

def measure(cases, predictions):
    assert len(predictions)==4*len(cases)
    result=dict(contexts=len(cases),single_correct=0,single_total=2*len(cases),both_singles_correct=0,multi_correct=0,multi_total=2*len(cases),both_orders_correct=0,composed_when_singles_correct=0,composed_when_singles_total=0,unordered_correct=0,count_correct=0,oracle_count_correct=0,top5_slots=0,required_slots=4*len(cases),same_order_pairs=0,correct_reversal_pairs=0)
    for i,case in enumerate(cases):
        p=predictions[4*i:4*i+4]; singles=all(x['correct'] for x in p[:2]); result['single_correct']+=sum(x['correct'] for x in p[:2]);result['both_singles_correct']+=singles;result['multi_correct']+=sum(x['correct'] for x in p[2:]);result['both_orders_correct']+=all(x['correct'] for x in p[2:]);result['composed_when_singles_correct']+=sum(x['correct'] for x in p[2:]) if singles else 0;result['composed_when_singles_total']+=2*singles
        result['same_order_pairs']+=p[2]['selected_indices']==p[3]['selected_indices']
        result['correct_reversal_pairs']+=all(x['correct'] for x in p[2:])
        for r,x in zip(case['rows'][2:],p[2:]):
            result['unordered_correct']+=len(x['selected_indices'])==2 and x['ended'] and (all(j in t for j,t in zip(x['selected_indices'],r['target'])) or all(j in t for j,t in zip(x['selected_indices'][::-1],r['target'])))
            result['count_correct']+=x['count_correct'];result['oracle_count_correct']+=x['oracle_count_correct'];result['top5_slots']+=x['gold_top5_slots']
    return result
